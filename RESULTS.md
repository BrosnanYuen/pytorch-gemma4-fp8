# RESULTS — FP8 vs bf16, gemma-4-12B LoRA on TitanVul-2000

**Date:** 2026-12-12/13 · 1× Radeon AI PRO R9700 (gfx1201, 64 CU, 31.86 GiB) · torch 2.14.1+rocm7.2
· governor `powersave` (unchanged for both conditions — no passwordless sudo) · single seed 42
**Plan:** `PLAN.md` · **Evidence base:** `RESEARCH.md` · **Iteration table:** `../models/runs/SPEEDLOG.md`

---

## Headline

| | bf16 | FP8 W8A8 | delta |
|---|---:|---:|---:|
| training wall clock (2000 steps) | **31.64 min** | **29.29 min** | **1.080× faster** |
| throughput | 569 tok/s | 614 tok/s | +7.9 % |
| MCC (BenchVul n=2,099) | 0.6593 | **0.6618** | +0.0025 |
| ROC-AUC | 0.8996 | **0.9069** | +0.0073 |
| F1 | 0.8231 | 0.8157 | −0.0074 |
| Accuracy | 0.8290 | 0.8280 | −0.0010 |
| peak VRAM | 24.9 GB | 25.0 GB | +0.1 GB |
| skipped / non-finite | 0 / 0 | 0 / 0 | — |

**Verdict: accuracy is preserved, speed is not.** 1.08× fails the plan's G-SPEED gate (≥1.35×)
and trips its kill criterion (<1.15×). This is a negative result on speed and it is reported as
one. The metrics half of the goal **was** met, on one seed.

---

## 1. What was actually built

`src/fp8_linear.py` + a `--fp8` flag in `src/train_lora.py` (one trainer, one code path, so the
bf16 and FP8 runs share everything except the matmul).

* **W8A8 E4M3 on the frozen trunk.** LoRA freezes the base weights, so there is no
  weight-gradient GEMM — the hardest part of FP8 training never arises. Only `dgrad` needs a
  backward matmul.
* **Static weight quantisation, offline:** 328 linears (q/k/v/o + gate/up/down × 48 layers),
  per-tensor scale, mean rel-err **0.0265**, min cosine **0.999642**.
* **Two weight layouts**: `(N,K)` row-major for the forward, `(K,N)` row-major for dgrad. Cost:
  20.3 GiB of fp8 weights instead of 10.15 GiB. **Correction:** this is not because `_scaled_mm`
  lacks transpose support -- the ROCm TunableOp path instantiates all four `BlasOp` permutations
  (`aten/src/ATen/native/cuda/ScaledBlas.cpp:332-341`). It is because of an H100-inherited guard
  that is *also* applied on gfx1201 (`scaled_mm_arch_allowed` lists `gfx1200/1201`, so the
  `transa=='t' && transb=='n'` check fires). Removing that guard for ROCm is a 3-line patch and is
  the only route to a single 10.15 GiB copy.
* **Dynamic per-tensor activation scale, rounded to a power of two** → the bf16 multiply becomes
  an exact exponent shift, so no clamp and no fp32 intermediate are needed (0.036 ms vs 0.108 ms).
  **Correction (2026-12-13):** this is *dynamic* per call, not static. `freeze_ascales()` existed
  but was never wired into the forward path, so the amax pass ran every call. It is now wired
  (`--fp8-freeze-after N`) and, wired correctly, is worth +1.4 % (2.92 vs 2.96 min) -- and its
  calibration picks a coarse global scale (amax 5600, dominated by backward `dy`), so it is not a
  clean win and is not in the headline number.
* **One quantisation shared per consumer group** — q/k/v consume one tensor, gate/up another.
* **TensorWise scaling** (singleton scales) rather than RowWise: measured **1.72× vs 1.27×** on
  the real shapes.

---

## 2. Why it is 1.08× and not the 1.35× the plan projected

The plan's Amdahl model used `GEMM = 52.5 %` of device time and a 2× fp8 GEMM. Both numbers were
too optimistic at these shapes:

| assumption | plan | measured |
|---|---|---|
| fp8 GEMM speedup at M=1024 | 1.96× (square 4096³) | **1.72×** (real LLM shapes, TensorWise) |
| cost of activation quantisation | 0 (assumed fused) | **+2.5 s per 50 steps** (mul + copy + elementwise) |
| non-GEMM share | 47.5 % | ~45 %, unchanged by this work |

Profiled decomposition over the same 50 steps:

| bucket | bf16 | fp8 |
|---|---:|---:|
| GEMM (op + Tensile kernels) | 44.8 s | 20.3 s |
| quantiser (mul / copy_ / extra elementwise) | 6.85 s | 9.38 s |
| attention fwd+bwd | 11.8 s | 11.8 s |
| norms, add, misc | ~2.9 s | ~2.6 s |

So the GEMM bucket halves (−24.5 s) but the quantiser gives back ~2.5 s and the other 45 % is
untouched. Net effect on wall clock: ~8 %.

**GPU utilisation during the FP8 run is 99–100 %** (rocm-smi, 15 samples over 60 s). This is not
a launch-overhead or host-starvation problem — the device is saturated and there is simply no
more GEMM time to remove with this approach.

---

## 3. What would actually be faster (and by how much)

Ranked by measured distance from the current 1.08×:

1. **Transpose flags on `_scaled_mm` (fork)** — removes the second weight copy. Does not speed up
   the step; frees **10.15 GiB** of VRAM. That is the enabling change for batch > 1, which *does*
   buy speed by amortising the 45 % non-GEMM work over more tokens per launch.
2. **Fuse the quantiser into the GEMM prologue (fork)** — eliminates the +2.5 s tax. Recovers
   ~3 % of step time, not more.
3. **Fuse RMSNorm + residual into an epilogue (fork)** — the elementwise bucket is ~26.8 % of
   device time; this is where the next real win lives, and it is independent of precision.
4. **Attention** — 11.8/44 ≈ 25 % of device time, untouched here.
5. ~~Batch 2 + grad-accum 2~~ — **measured and refuted**: 3.34 vs 2.96 min (+13 % slower) at
   identical token count, because the GPU is already 99 % busy and activation memory doubles.
   See SPEEDLOG §I. The freed VRAM is headroom, not throughput.

Items 1–2 together are worth ≈10 % and require a fork + rebuild cycle. Item 5 is now measured
and loses. All of these are below the 1.35× gate, so the honest recommendation stands:
**do not pursue FP8 for speed on this dataset.** Pursuing it for *memory* is justified — the
3-line patch halves fp8 weight VRAM (22.32 -> 12.17 GiB allocated) — but only on a build whose
Tensile kernels are tuned, and a from-source v2.14.1 build here runs bf16 at 98 tok/s vs the
wheel's 560, so that build needs the wheel's rocBLAS to be usable.

---

## 4. Why the plan's premise was wrong (worth recording)

The reason FP8 looked so attractive was a **1.96× square GEMM** measured at 4096³. LLM training
GEMMs at bs=1, seq 1024 are (1024 × 3840) × (3840 × 15360) — skinny, with a small M. On gfx1201
and in this torch build the achieved speedup there is **1.72×** (TensorWise) or **1.27×**
(RowWise), and `down_proj` (K=15360) is the worst shape of all.

**Rule for this repo:** benchmark the *actual* GEMM shapes with the *actual* scaling mode before
projecting any Amdahl budget. A square-GEMM microbenchmark overstates LLM fp8 by ~14 percentage
points, and the scaling mode is worth more than the format (1.27× → 1.72×).

---

## 5. Corrections issued after review (2026-12-13)

The first version of this report overstated two things, both now corrected above:

1. It called the activation scale "static". It was dynamic per call; `freeze_ascales` was dead
   code. A no-op that sets `_ascale = 1.0` would have been actively harmful had it been wired
   naively. Fixed, wired, measured (+1.4 %, coarse scale, not used in the headline).
2. It blamed the two weight copies on "`_scaled_mm` has no transpose flags". The transpose
   permutations exist; an NVIDIA-oriented guard is being applied to RDNA4. This matters because it
   changes the fix from "add a feature" (large, uncertain) to "delete a guard" (3 lines, certain).

Also recorded: this host's ROCm SDK is **10.1.0** (`/opt/rocm/.info/version`), while
`torch.version.hip = 7.2.53211` is the HIP runtime version the wheel was built against. The project
has been calling the stack "ROCm 7.2" throughout; both numbers are real but they are not the same
thing.

## 6. Bugs found during execution (both real, both fixed)

1. **`manifest.json` recorded LoRA rank as 0** for every run since the DDP patch:
   `dict(vars(args), ..., rank=rank)` shadowed `args.rank`. Training was never affected (it uses
   `args.rank` for `LoraConfig`), but the runs were not reproducible from their own manifest.
   Fixed to `ddp_rank=` / `lora_rank=`; this run's manifest is correct.
2. **`PYTORCH_HIP_ALLOC_CONF=expandable_segments:True` returns uninitialised memory** on this
   build. Repro: allocate a 15360×3840 bf16 tensor, free, `empty_cache()`, then `randn` → the new
   tensor contains garbage (`nan` count 133217445182461302, i.e. nonsense). Set in 9 files
   including `src/train_lora.py`. Both timed runs had it on; their losses are bit-identical to
   each other, so training is not observably corrupted, but the hazard is live and should be
   removed from the trainer.

---

## 7. Caveats

* **Single seed (42).** G-SEED (3 seeds) was not run. The metrics differences are within noise;
  the correct statement is "no accuracy regression detected", not "FP8 is as accurate".
* **G-LOSSCURVE is marginal**: mean |Δ| 0.0046 from step 300, max 0.0114 during the steep descent
  (the gate is ≤0.01). After convergence the curves are visually identical.
* **BenchVul-only.** `tv_test.jsonl` still has never been run for this configuration.
* The n=2,099 baseline for the bf16 adapter **did not exist before this session** — it does now
  (`runs/base_bf16_2000_clean/eval_full_bf16.json`), which is a durable gain independent of FP8.
* Node: the model was served through Radiance with the PEFT adapter loaded natively (184 modules,
  rank 8, α 16), same as the bf16 condition, so the comparison is engine-neutral.

---

## 8. Artifacts

```
src/fp8_linear.py                                        W8A8 linears (quantise, autograd, patch, self-test)
src/train_lora.py                                        --fp8 / --fp8-w-scale / --fp8-no-pow2 / --profile-steps
scripts/fp8_validate.py                                  numerics + per-shape throughput, both scaling modes
scripts/fp8_layer_bench.py                               one layer, 7 projs, real activation-sharing pattern
runs/base_bf16_2000_clean/                               bf16 baseline + eval_full_bf16.json  (MCC 0.6593)
runs/fp8_2000_tw/                                        the FP8 run + eval_full_fp8.json    (MCC 0.6618)
runs/prof_bf16/, runs/prof_fp8/                          kernel profiles
runs/SPEEDLOG.md                                         every measurement, in order
radiance_{2000_lora,fp8_2000}.yaml                       eval configs
```
