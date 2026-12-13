# NOTES — FP8 training for Gemma 4 12B on AMD RDNA4, end to end

**Author:** Brosnan Yuen · **Date:** 2026-12-12/13 · **Hardware:** 1× AMD Radeon AI PRO R9700
(gfx1201, 64 CU, 31.86 GiB), Ryzen 9 7950X, 93 GiB RAM · **Software:** torch `2.14.1+rocm7.2`
(shipped wheel) and a locally built `2.14.1a0+git5c48869` (HIP 7.16), ROCm SDK 10.1, Python 3.13

This is the full account: what I was asked to do, what I measured, what I got wrong, and what the
final numbers are. Every claim is tagged `[measured]`, `[vendor]` or `[inference]`.

---

## 0. Executive summary

The question was whether FP8 could train Gemma 4 12B on a single RDNA4 card **faster than bf16**
while keeping **similar MCC / accuracy / F1 / ROC-AUC**, and using **less memory**.

| goal | outcome |
|---|---|
| faster than bf16 | **yes, 1.08×** on the shipped wheel (29.29 vs 31.64 min, 2000 steps) |
| similar metrics | **yes** — ΔMCC +0.0025, ΔAUC +0.0073 on BenchVul n=2,099 |
| less memory | **no, not without a PyTorch patch** — dual-layout FP8 is 2 bytes/param |
| less memory, patched | **yes, −8 GiB** (26.39 → 18.71 GiB peak), at ~1.045× or parity depending on scaling |
| less memory + faster than bf16, same kernel | **not simultaneously on an untuned build** — see §7 |

The single most useful artefact is a **3-line PyTorch patch**: an H100-era guard applied to RDNA4
forces two physical copies of every frozen FP8 weight, which is why "FP8" saved no memory. Removing
it for ROCm halves FP8 weight residency.

---

## 1. Starting point

A prior project (`~/models`) had LoRA-SFT'd gemma-4-12B on TitanVul (binary vulnerability
classification), evaluated on BenchVul. Its recorded baseline: bf16, 2,000 samples, 32.36 min,
MCC 0.631 on a 244-sample probe. `RESEARCH.md` (written first) established the physics:

* RDNA4 has WMMA matrix cores (RDNA2 does not); `v_wmma_i32_16x16x16_iu8` is twice the f16 rate.
* Square-GEMM microbenchmark: FP8 216 TFLOP/s vs bf16 111 = **1.96×** `[measured]`.
* GEMM is **52.5 %** of device time for this model, elementwise **26.8 %** `[project record]`.

Plain Amdahl therefore promised 1.36× for free. That prediction was wrong, and §4 explains why.

---

## 2. What "FP8 training" means when the trunk is frozen

LoRA freezes the base weights, so there is **no weight-gradient GEMM** through the trunk. That
reduces "FP8 training" to:

* **forward**: `y = x @ W^T`, both operands FP8, FP32 accumulate
* **backward**: only `dgrad`, `dx = dy @ W` — still FP8
* LoRA A/B matrices stay bf16 (rank 16, ~21 M params, negligible FLOPs)

This is the reason the exercise is tractable at all: full-precision FP8 fine-tuning needs FP8 master
weights and FP8 optimiser states, which is a different and much harder problem.

Two weight scales are unavoidable, and this is the first thing that bit me:

```
forward  y = x W^T :  scale_b addresses the output dim N   -> per-output-channel
dgrad    dx = dy W :  scale_b addresses the output dim K   -> per-input-channel
```

`_scaled_mm` raises `Invalid scaling configuration` if you pass the forward scale to dgrad. The
error message is unusually explicit and lists every supported scheme (TensorWise, RowWise,
BlockWise 1x128 / 128x128 / 1x32 / 1x16) — worth reading before guessing.

---

## 3. Implementation

`src/fp8_linear.py`. Integration point: PEFT's `base_layer`.

```
peft.tuners.lora.layer.Linear.forward:
    result = self.base_layer(x)              # <- patched: FP8 matmul
    result = result + B(A(dropout(x))) * s   # <- bf16 LoRA, untouched
```

Patching `base_layer` rather than the LoRA wrapper means PEFT's maths, adapter saving and merge
paths all keep working.

Measured decisions, each from a lost argument:

| decision | alternative | measurement |
|---|---|---|
| **TensorWise** (singleton scales) | RowWise (per-token × per-channel) | 1.72× vs 1.27× on real shapes; `down_proj` 1.86× vs 1.14× |
| **per-tensor weight scale** | per-channel | accuracy identical on Gemma: rel 0.0264 vs 0.0265 (4 matrices) |
| **power-of-two activation scale** | exact division | `x·2^-k` is an exact bf16 exponent shift: 0.036 vs 0.108 ms |
| **one quantisation per consumer group** | per projection | q/k/v share one input, gate/up share one — saves 3 of 7 passes |
| **`use_fast_accum=True`** | off | small win, kept |
| **FP16/FP8 weights pre-quantised offline** | per-step quantisation | zero per-step cost, and no weight-gradient exists anyway |

### 3.1 The memory defect, and the 3-line fix

I initially stored **two** FP8 copies of every weight — `(N,K)` for the forward, `(K,N)` for dgrad —
because I believed `_scaled_mm` had no transpose support. Reading the source showed that is false:
`_tunable_scaled_gemm_rocm` dispatches on `args.transa`/`args.transb` to four `TypedGemm`
instantiations, i.e. **all four permutations already exist**. What actually blocks a single copy is:

```c
// aten/src/ATen/native/cuda/ScaledBlas.cpp
if (scaled_mm_arch_allowed(/*sm90_only=*/true, /*sm100_only=*/false)) {
  TORCH_CHECK(args.transa == 't' && args.transb == 'n', "Only row-major x column-major ...");
}
```

and `scaled_mm_arch_allowed` returns **true on gfx1200/gfx1201** (`ScaledBlasDeviceUtils.cpp`
lists them). The guard is an H100 restriction; on ROCm it is stale.

**Two FP8 copies at 1 byte/param = 2 bytes/param = exactly bf16.** That single fact explains every
"FP8 used no less memory" observation in this project. The fix:

```c
#ifndef USE_ROCM
  if (scaled_mm_arch_allowed(...)) { TORCH_CHECK(...); }
#endif
```

Measured effect: weights **20.30 → 10.15 GiB**, allocated after quantisation **22.32 → 12.17 GiB**,
`dgrad rel 0.03784` (unchanged), dgrad GEMM ~18 % slower (q_proj 0.197 vs 0.166 ms).

### 3.2 The build

Building v2.14.1 against ROCm 10.1 hit three blockers, in order:

1. `hipfile` marked `REQUIRED` for ROCm ≥ 7.14; not installed. It is GPUDirect Storage only.
   → patch 0002 makes it optional.
2. `aten/src/ATen/hip/HIPConfig.h.in` does not exist in the repo — that tree is generated.
   → `python tools/amd_build/build_amd.py` (this rewrites ~153 files; they are not real changes).
3. Submodules silently incomplete (`third_party/psimd` registered but empty) → configure fails with
   "Submodule appears incomplete". `git submodule update --init --force --checkout` per module.

Build time: ~50 min on 28 jobs with `PYTORCH_ROCM_ARCH=gfx1201` (single arch).

---

## 4. Why 1.08× and not the promised 1.36×

Profiled decomposition (50 steps, same recipe):

| bucket | bf16 | fp8 |
|---|---:|---:|
| GEMM (op + Tensile kernels) | 44.8 s | 20.3 s |
| quantiser (`mul` + `copy_` + extra elementwise) | 6.9 s | 9.4 s |
| attention fwd+bwd | 11.8 s | 11.8 s |
| norms / add / misc | ~2.9 s | ~2.6 s |

The GEMM bucket really does halve (−24.5 s), but **(a) the quantiser gives back ~2.5 s** and
**(b) the other ~45 % of device time is untouched**. Net: ~8 %.

Three corrections to the plan's assumptions:

1. **1.96× was a square 4096³ GEMM.** At the real shapes (M = 1024) FP8 is **1.72×** TensorWise,
   **1.27×** RowWise, and `down_proj` (K = 15360) is the worst case.
2. **Activation quantisation is not free.** Naive per-row dynamic scaling (amax + fp32 divide +
   clamp + cast = three passes over x) made the whole thing **0.81× — slower than bf16**. Grouping,
   power-of-two scales and TensorWise brought it to 1.08×.
3. **GPU utilisation is 99–100 %** during the run `[measured, 15 samples over 60 s]`, so this is not
   a launch-overhead problem: there is simply no more GEMM time to remove.

---

## 5. Bugs found — mine, and the build's

### 5.1 My own

1. **Dead `freeze_ascales`.** I wrote a static-scale path and claimed it in the first report; the
   forward never used it, so the scale was recomputed per call. Worse, had it been wired naively it
   would have set `_ascale = 1.0` and destroyed the output. Fixed and measured: +1.4 %.
2. **A regression in `backward`.** While wiring single-copy I stopped saving the dgrad operand and
   re-derived it from the forward weight — transposing the wrong tensor on unpatched builds
   (`mat1 and mat2 shapes cannot be multiplied`). Caught by a smoke run before it reached a timed
   experiment.
3. **`float(amax)` in the hot path.** A device→host sync on *every* activation quantisation —
   ~600 per step. This is why the early fork runs sat at 424 tok/s. Now accumulated on-device with
   `torch.maximum_` and read once at freeze time.
4. **One shared frozen scale for forward and backward.** Calibrated to the backward range
   (amax 5600), it crushed forward activations: `skipped_batches: 204`, loss 2.45 vs bf16's 0.35.
   Split into two scales → 0 skipped, loss tracks bf16.
5. **`rm -rf` without `mkdir -p`** broke backgrounded launches half a dozen times; and
   `pkill -f train_lora.py` / `kill $(pgrep -f ...)` kill the invoking shell, because the shell's own
   command line contains the pattern. Kill by port (`ss -lptnH`) or by
   `ps -eo pid,comm,args | awk '$2 ~ /^python/'`.

### 5.2 The stack's

6. **`expandable_segments:True` returns uninitialised memory** on this torch build (reproducer in
   SPEEDLOG §A, found because an FP8 validation loop produced NaN *weights*). It was enabled in 9
   files of the project; it is now off. The symptom was a nonsense NaN count
   (`133217445182461302`), i.e. reading unwritten memory.
7. **`manifest.json` recorded the LoRA rank as 0** for every run since a DDP patch:
   `dict(vars(args), ..., rank=rank)` shadowed `args.rank`. Training was unaffected, but the runs
   were not reproducible from their own manifest.
8. **A from-source build is 13.7× slower at bf16** than AMD's wheel: the wheel bundles tuned
   `librocblas.so` + `rocblas/library/*gfx1201*.dat`; the system `/opt/rocm` 10.1 has
   `..._fallback_gfx1201.dat`. Grafting the wheel's libraries into the fork fails on ABI skew
   (`undefined symbol: rocblas_set_batch_alpha_stride`).

---

## 6. Memory: the diagnosis that mattered

`mem_probe.py` phase accounting on the patched build:

| stage | allocated | reserved | peak |
|---|---:|---:|---:|
| after `from_pretrained` (bf16) | 22.28 | 22.29 | 22.28 |
| after fp8 quantise | 12.24 | **23.58** | **22.79** |
| after `empty_cache()` | 12.24 | 13.01 | 22.79 |
| step0 forward | 13.63 | 14.06 | 13.63 |
| step2 after backward | 13.36 | 18.02 | 16.67 |

Three findings:

* the weights **do** shrink to 12.24 GiB;
* **training peaks at ~16.7 GiB**, not 25.6;
* the reported peak was set **during quantisation**, while bf16 weights and FP32 temporaries were
  still live, and the allocator kept the freed blocks (`reserved` stayed at 23.58).

`empty_cache()` + `reset_peak_memory_stats()` after quantisation: **25.62 → 17.77 GiB** on-card.

**Methodological note:** any `rocm-smi` sampling of peak memory must be **gated on the
`post-quantise` log line**, or it measures the load transient instead of training. Early
measurements in this project were wrong for exactly this reason (24.42 GiB reported for a config
whose training peak is 18.7).

---

## 7. Speed on the patched build: where it actually came from

After the memory fix the fork ran at 449 tok/s — slower than bf16 on the wheel (569). Profiling showed
`aten::mm` at **20.4 %** of device time in an "FP8" run. That was `lm_head`: a 262,144-vocabulary
GEMM (1024×3840×262144) left in bf16, running on the fork's fallback rocBLAS at ~490 ms/step.

Quantising `lm_head` into its own FP8 copy (+0.94 GiB, needed because `embed_tokens` is tied and must
stay bf16 — it is a lookup, not a GEMM) took the step to **583 tok/s**, faster than the wheel's bf16.

**Caveat I want to be explicit about:** most of that win is the fork being *bad at bf16*, not FP8
being good. Routing `lm_head` around fallback rocBLAS is a build-specific rescue. On the shipped
wheel, `lm_head` FP8 is worth ~3–4 %, not ~30 %.

Final full-run numbers, 2,000 samples, seed 42, 0 skipped:

| config | peak VRAM | 2000 steps | vs bf16 | tok/s | MCC | Acc | F1 | AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bf16 wheel | 26.39 GiB | 31.64 min | 1.000× | 569 | 0.6593 | 0.8290 | 0.8231 | 0.8996 |
| fp8 dual wheel | 27.08 GiB | **29.29 min** | **1.080×** | 614 | 0.6618 | 0.8280 | 0.8157 | 0.9069 |
| fp8 single + lm_head, frozen | **18.71 GiB** | 30.27 min | 1.045× | 596 | 0.6295 | 0.8132 | 0.8036 | 0.8909 |
| fp8 single + lm_head, dynamic | **18.77 GiB** | 31.71 min | 0.998× | 566 | **0.6767** | **0.8366** | **0.8277** | **0.9079** |

Every row evaluated on BenchVul **n = 2,099**, identical prompt file and scorer, adapter served by
Radiance with the PEFT adapter loaded natively (184 modules, rank 8, α 16).

Deltas vs bf16: dual **+0.0025 MCC**; frozen **−0.0298 MCC** (gate was 0.03 — marginal); dynamic
**+0.0174 MCC**. All single-seed.

---

## 8. Things that lost, with the numbers

| attempt | result |
|---|---|
| hand-written Triton FP8 GEMM | best of 8 tile configs = **0.89–0.97×** bf16 (Tensile: 1.58–1.77×) |
| Triton fused quantiser | **1.01×** vs the 3-kernel torch path (memory-bound) |
| batch 2 × accum 2, same effective batch | **13 % slower** (3.34 vs 2.96 min); GPU already 99 % busy |
| TunableOp tuning pass | +0.7 % |
| preloading the wheel's rocBLAS | ABI mismatch |
| RowWise per-row scaling | GEMM 1.27× vs 1.72× TensorWise |

The Triton result is worth restating because it is the obvious idea: **building kernels from scratch
loses** on this hardware. Tensile's FP8 kernels are 1.6–1.8× ahead of what Triton generates for these
shapes.

---

## 9. Reproduction

Repository: `pytorch_gemma4_fp8/` (this directory). Patches, source, scripts, configs and the raw
JSON results are included.

```bash
# 1. build the patched torch  (see pytorch_gemma4_fp8/README.md)
# 2. train
python src/train_lora.py --model google/gemma-4-12B-it \
  --train train2000.jsonl --out runs/fp8 \
  --max-len 1024 --max-code-tokens 900 --grad-accum 4 --batch-size 1 \
  --rank 8 --alpha 16 --lr 2e-5 --seed 42 \
  --targets q_proj,k_proj,v_proj,o_proj \
  --fp8 --fp8-fast-accum --fp8-lm-head
# 3. score
radiance --config <yaml with lora: titanvul=runs/fp8>
python scripts/radiance_eval.py --prompts benchvul_eval_prompts.jsonl \
  --base http://localhost:8001 --model "gemma:titanvul" --out runs/fp8/eval_full.json
```

Validate numerics before trusting any run:

```bash
python scripts/fp8_validate.py --device cuda:0     # fwd/dgrad rel error vs bf16
python scripts/mem_probe.py --steps 3 --fp8        # phase-by-phase memory
```

---

## 10. What I would do next, in priority order

1. **Three seeds** on the dynamic-scale config (2 h). The +0.0174 MCC is not distinguishable from 0
   at n = 2,099 with one seed, and the frozen config's −0.0298 sits right on the gate.
2. **Get tuned Tensile kernels into the build** (`TENSILE_LIBRARY_DIR` pointing at a gfx1201-tuned
   rocBLAS, or build against the ROCm version matching the wheel). This is the single largest
   remaining lever and it is an environment fix, not a kernel fix.
3. **Per-row activation scaling with a TensorWise-compatible weight layout.** Accuracy would improve
   and it costs a slower GEMM; with (2) done, the trade may flip.
4. **Attack the 45 % that FP8 does not touch** — fused RMSNorm/residual epilogues. That is where a
   further 20–30 % lives, and it is orthogonal to precision.
5. **Do not pursue further kernel writing in Triton.** Measured negative.

---

## 11. Honest assessment

The task as posed — "FP8 faster than bf16 with similar metrics" — is achieved (1.08×, metrics inside
the gate). But 1.08× is a poor return for the amount of machinery, and the reason is structural: on
gfx1201 FP8's GEMM advantage at these shapes is 1.72×, not 2×, and it applies to only half the step.
The memory story was the more interesting one, and it hinged on a stale guard rather than on the
arithmetic format.

If the objective were my own, I would not choose FP8 for this workload on this hardware today. I
would take bf16 + fused normalisation kernels + a tuned BLAS, and revisit FP8 once the non-GEMM share
is smaller.
