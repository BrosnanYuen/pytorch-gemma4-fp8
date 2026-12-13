# SPEEDLOG — FP8 vs bf16 on gemma-4-12B / TitanVul-2000 / 1×R9700

Every row is a measurement, never an estimate. `vs bf16` is wall-clock ratio on the
training loop only (`summary.json: minutes`, which excludes model load).

Reference protocol: `data/processed/train2000.jsonl` (sha1 `896cd477…4209e90`), seed 42,
LoRA r=8 α=16 q/k/v/o, lr 2e-5 cosine, bs 1 × accum 4, seq 1024/900, `cuda:0`, nothing
else on either GPU, governor `powersave` (both conditions — no sudo).

## Phase 0 — baseline

| run | config | minutes | tok/s | step s | peak VRAM | notes |
|---|---|---:|---:|---:|---:|---|
| `bf16_2000_gemma-4-12B-it` (old) | bf16, contended | **32.36** | 556 | 0.97 | 24.8 GB | ran beside 2 jobs on cuda:0 |
| `base_bf16_2000_clean` | bf16, clean | (running) | 566→570 | ~0.96 | 24.9 GB | identical loss traj to the old run |

Model load: 182.6 s cold / 7.7 s warm. Excluded from `minutes`; warm the page cache before
any timed run so the wall-clock wait is comparable too.

## Iterations

| iter | change | 200-step s | vs prev | vs bf16 | loss Δ (100 st) | metrics gate | keep? | note |
|---|---|---|---|---|---|---|---|---|
| — | *(nothing yet — Phase 2 starts after the baseline lands)* | | | | | | | |

## Findings so far

1. **`manifest.json` misreported the LoRA rank as 0** for every run since the DDP patch:
   `dict(vars(args), ..., rank=rank)` shadowed `args.rank`. Fixed to `ddp_rank=` / `lora_rank=`.
   Training was never affected (it uses `args.rank` to build `LoraConfig`).
2. **Contention costs ~2.5 %** (556 → 570 tok/s), not enough to change any decision, but the
   clean number is the denominator from here on.
3. `peak VRAM` reads 24.9 GB on a clean run but 0.0 GB in the earlier contended run — the
   probe is flaky, not the memory.

## Phase 0/2 findings (measured 2026-12-12, gfx1201, torch 2.14.1+rocm7.2)

### A. `expandable_segments:True` returns uninitialised memory on this build

```
with expandable_segments:   iter2 x nan=133217445182461302   <- nonsense count, i.e. unwritten memory
default allocator:          iter2 x nan=0
```

Repro: alloc a 15360x3840 bf16 tensor + its fp8 views, free, `empty_cache()`, then
`torch.randn(1024,3840)`. With `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True` the new
tensor contains garbage. It is set in 9 of our files including `src/train_lora.py`, so **both
timed bf16 runs so far had it on** — their losses are bit-identical to each other, so training
is not observably corrupted, but it is a latent hazard and must be treated as such.

### B. FP8 GEMM is 1.34x at LLM shapes, but the full path is 0.81x

| bucket (M=1024) | bf16 ms | fp8 gemm-only ms | fp8 full ms |
|---|---:|---:|---:|
| 7 projs, 1 layer | 3.85 | 2.87 (**1.34x**) | 4.78 (**0.81x**) |

Amdahl at a 970 ms step: gemm-only **1.05x**, full **0.96x**.
Per-shape gemm-only speedups: q 1.42x, k 1.39x, v 1.51x, o 1.33x, gate 1.44x, up 1.43x,
**down 1.15x**. Note the square-GEMM 1.96x measured earlier does **not** transfer to these
shapes, and `down_proj` (K=15360) is the weak one.

**Cause of 1.34 -> 0.81:** per-call activation quantisation (amax + fp32 divide + cast = 3
passes over x). For k_proj the GEMM is only 0.13 ms while the quantiser is ~0.13 ms.
**Fix to test:** (1) quantise x once per *consumer group* — q/k/v share one input, gate/up share
one; (2) static per-tensor activation scale (cast only, no reduction, no divide).

### C. Quantising only LoRA targets caps the win at 1.01x

First FP8 run patched only PEFT `lora.Linear` base layers = q/k/v/o = 184 linears. The MLP
(gate/up/down) is **not** a LoRA target, so it stayed bf16 -- and those three matrices carry
~79% of the linear FLOPs. Result: 3.18 min vs 3.21 min bf16 = **1.01x**. Extending the patch
to plain `mlp.*` nn.Linear (328 linears total) moved it to 2.96 min = **1.08x**.

### D. `_scaled_mm` on gfx1201: TensorWise is 1.35x faster than RowWise

| scaler | q | k | gate | down | 4-shape total |
|---|---:|---:|---:|---:|---:|
| RowWise (per-token A × per-channel B) | 1.34x | 1.52x | 1.40x | 1.14x | **1.27x** |
| RowWise + fast_accum | 1.43x | 1.52x | 1.39x | 1.25x | **1.33x** |
| **TensorWise (singleton scales)** | **1.61x** | 1.51x | **1.70x** | **1.86x** | **1.72x** |

`down_proj` (K=15360) is the shape most penalised by RowWise: 1.14x -> 1.86x.
Per-tensor weight scales cost **nothing** in accuracy on real gemma weights:
rel 0.0264 (per-tensor) vs 0.0265 (per-channel), ratio 1.00x on four matrices
(down, gate, q@24, o@47). So the fast path is free.

### E. Activation scaling must be free: power-of-two scales

| quantiser (M=1024, K=3840) | ms |
|---|---:|
| fp32 div + clamp + cast | 0.108 |
| fp32 mul + cast | 0.066 |
| **bf16 mul + cast (pow2 scale -> exact exponent shift)** | **0.036** |
| cast only, no scale | 0.013 |
| row amax (alone) | 0.027 |

With `s = 2^ceil(log2(amax/448))`, `x * 2^-k` is an exact bf16 exponent shift, so no clamp is
needed and the quantiser is 3x cheaper than the naive fp32 path.

## Phase 2 result — THE REAL NUMBERS

| run | config | minutes | tok/s | vs bf16 | peak VRAM |
|---|---|---:|---:|---:|---:|
| `base_bf16_2000_clean` | bf16 | **31.64** | 569 | 1.000x | 24.9 GB |
| `proxy_fp8_tw_200` (200 steps) | fp8, LoRA targets only | 3.18 | 570 | 1.01x | 24.9 GB |
| `proxy_fp8_all_200` (200 steps) | fp8, all 328 linears | 2.96 | 614 | 1.08x | 25.0 GB |
| **`fp8_2000_tw`** | **fp8 all-linear, TensorWise, fast_accum, pow2** | **29.29** | **614** | **1.080x** | 25.0 GB |

**G-SPEED (>=1.35x): FAIL.** **Kill criterion (<1.15x): triggered.**

### Why 1.08x and not 1.25x — the measured decomposition

| bucket (profiled, 50 steps) | bf16 | fp8 | delta |
|---|---:|---:|---:|
| GEMM (`aten::mm` / `aten::_scaled_mm` + Tensile kernels) | 26.5 s + 18.3 s | 11.3 s + 9.0 s | **-24.5 s** |
| `aten::mul` (quantiser + rope/gating) | 4.42 s | 5.05 s | +0.63 s |
| `aten::copy_` (casts) | 2.43 s | 3.08 s | +0.65 s |
| extra elementwise kernel (`128,8` unroll) | ~0 | 1.25 s | +1.25 s |
| attention fwd+bwd | 11.8 s | 11.8 s | 0 |
| norms / add / misc | ~2.9 s | ~2.6 s | ~0 |

The GEMM bucket really does shrink ~2x, but (a) the quantiser adds ~2.5 s back, and (b) the
other ~45% of device time is untouched. GPU utilisation during the fp8 run is **99-100%**
(measured), so this is not a launch-overhead problem -- there is simply no more GEMM left to
remove.

### Metrics (BenchVul full, n=2099, identical prompts + scorer)

| metric | bf16 adapter | fp8 adapter | delta | gate | verdict |
|---|---:|---:|---:|---|---|
| MCC | 0.6593 | **0.6618** | **+0.0025** | <=0.03 | PASS |
| ROC-AUC | 0.8996 | **0.9069** | **+0.0073** | <=0.02 | PASS |
| F1 | 0.8231 | 0.8157 | -0.0074 | <=0.03 | PASS |
| Accuracy | 0.8290 | 0.8280 | -0.0010 | <=0.02 | PASS |

**G-METRIC: PASS** (seed 42 only -- G-SEED not run, so this is a single-seed result).
Loss curves: mean |delta| 0.0046 from step 300, max 0.0114 during the steep descent (G-LOSSCURVE
is marginal by its <=0.01 rule and identical after convergence).

---

# Correction pass (2026-12-13) — three defects in the FP8 path, and what the fork actually buys

## F. The dual weight copy was never necessary — it was an NVIDIA guard applied to RDNA4

`_scaled_mm` on ROCm instantiates **all four** BLAS op permutations
(`aten/src/ATen/native/cuda/ScaledBlas.cpp:332-341`), so transposed layouts *are* supported.
What blocked a single weight copy is one line inherited from the H100 path:

```c
if (scaled_mm_arch_allowed(/*sm90_only=*/true, ...))   // TRUE on gfx1200/gfx1201 too
  TORCH_CHECK(args.transa == 't' && args.transb == 'n', "Only row-major x column-major ...");
```

The forward wants mat2 = W^T (contraction over K), dgrad wants mat2 = W (contraction over N);
the guard forces both to be column-major, which requires the weight in two physical layouts.
At 1 byte/elem that is 2 bytes/param = **exactly bf16 with none of the saving** (verified:
weights 20.30 GiB dual vs 10.15 GiB single, `embed_tokens` unchanged).

**Patch (3 lines, `#ifndef USE_ROCM` around the guard) — built and validated:**

| check | stock wheel | patched v2.14.1 build |
|---|---|---|
| `_scaled_mm(dy8, W_rowmajor)` | rejected (cuBLASLt layout error) | **accepted**, dgrad rel 0.03784 |
| fp8 weights resident | 20.30 GiB | **10.15 GiB** |
| `post-fp8 vram allocated` | 22.32 GiB | **12.17 GiB** |
| bf16 200-step proxy | 560 tok/s | **98 tok/s** (build has no tuned Tensile for gfx1201) |

So the patch is correct and halves weight VRAM, but **the from-source build cannot be used for
timing** — 5.7x slower at bf16 than AMD's wheel. Validating speed needs the wheel's tuned
rocBLAS (`TENSILE_LIBRARY_DIR` / prebuilt rocBLAS), which was not attempted here.

Cost of single-copy on the *dgrad* GEMM, measured on the patched build:

| proj | fwd ms | dgrad 1-copy (NN) | dgrad 2-copy (TN) |
|---|---:|---:|---:|
| q 4096x3840 | 0.169 | 0.197 | 0.166 |
| gate 15360x3840 | 0.526 | 0.596 | 0.549 |
| down 3840x15360 | 0.517 | 0.580 | 0.528 |

~18 % slower dgrad, i.e. ~5 % slower step, in exchange for 10.15 GiB.

## G. `freeze_ascales` was dead code

`_fp8_forward` never passed `ascale`, so the scale was recomputed every call; the "static
per-tensor scale" claim in `reports/RESULTS_fp8_gemma12b.md` was false. Now wired
(`--fp8-freeze-after N`) and measured: **2.92 vs 2.96 min (+1.4 %)**, but the calibration picks
one global scale (amax 5600, dominated by backward `dy`), so it is coarse and not adopted.

## H. A regression I introduced, caught before it mattered

While wiring single-copy I stopped saving the dgrad operand and re-derived it from the forward
weight, which transposes the wrong tensor on the stock build (`mat1 and mat2 shapes cannot be
multiplied`). Fixed: backward now saves `wq_kn if wq_kn is not None else wq` and transposes only
in the dual-copy case. The 1.08x headline was measured **before** these edits and is unaffected.

## I. Batch 2 (the "use the freed VRAM" hypothesis) — measured, refuted

Same token count (107,649), batch 2 x grad-accum 2 vs batch 1 x grad-accum 4:

| config | minutes | peak VRAM |
|---|---:|---:|
| bs 1, accum 4, fp8 | **2.96** | 25.0 GB |
| bs 2, accum 2, fp8 | **3.34** | 27.3 GB |

**13 % slower.** The GPU was already 99-100 % busy at bs 1, so there was no idle time for a
larger batch to reclaim, while activation memory doubled. The freed 10.15 GiB buys *headroom*
(longer sequences, larger models), not throughput.

## J. Building kernels from scratch loses

Hand-written Triton fp8 GEMM (validated numerically at the real shapes), best of 8 tile configs:

| shape | bf16 (Tensile) | Triton fp8 best | torch `_scaled_mm` fp8 |
|---|---:|---:|---:|
| gate 15360x3840 | 1.007 ms | 1.042 ms (0.97x) | 0.568 ms (1.77x) |
| down 3840x15360 | 0.968 ms | 1.084 ms (0.89x) | 0.613 ms (1.58x) |

Tensile's fp8 kernels are 1.6-1.8x ahead of anything Triton generates for these shapes on
gfx1201. A from-scratch framework would have to reimplement Tensile-quality GEMMs first.

## K. Environment correction

`/opt/rocm/.info/version` = **10.1.0**; the forked build reports `hip 7.16.0` and device name
"AMD Radeon AI PRO R9700". `torch.version.hip = 7.2.53211` on the wheel is the HIP runtime the
wheel was built against, not the installed SDK. The project has been calling this "ROCm 7.2".

---

# L. Why the FP8 fork "used so much memory" — and the fix (2026-12-13)

## Diagnosis: the peak was quantisation-time, not training-time

Phase-by-phase accounting (`scripts/mem_probe.py`), fp8 single-copy on the patched build:

| stage | allocated | reserved | peak |
|---|---:|---:|---:|
| after `from_pretrained` (bf16) | 22.28 | 22.29 | 22.28 |
| after LoRA wrap | 22.32 | 22.33 | 22.32 |
| **after fp8 quantise** | **12.24** | **23.58** | **22.79** |
| after `empty_cache()` | 12.24 | **13.01** | 22.79 |
| step0 forward | 13.63 | 14.06 | 13.63 |
| step0 after backward | 13.28 | 16.91 | 16.48 |
| step2 after backward | 13.36 | 18.02 | 16.67 |

Three separate facts fall out:

1. **The weights really do shrink** to 12.24 GiB (`float8_e4m3fn` 10.15 + bf16 1.97 embeddings).
2. **Training peaks at ~16.7 GiB allocated / ~18 GiB reserved** — nothing like 25.6.
3. **The reported peak (22.79) was set during quantisation**, while the bf16 weights and the
   fp32 quantisation temporaries were still live, and the **reserved** total stayed at 23.58 GiB
   because the caching allocator kept the freed bf16 blocks. On-card `rocm-smi` therefore showed
   25.62 GiB for the whole run.

So it was not an FP8 cost at all: it was (a) the quantisation transient and (b) allocator
retention, and the project's `peak_gb()` only reports `max_memory_allocated`, which had already
recorded the transient.

## A second defect found in the same probe

In the hot path, `_TRACK_AMAX = max(_TRACK_AMAX, float(amax))` called `float()` on a CUDA tensor —
a **device→host sync on every activation quantisation**, ~600 per step (328 linears × fwd+bwd).
That is why the fork runs sat at 424-434 tok/s. Now accumulated on-device (`torch.maximum_` into a
CUDA scalar) and read once, at `freeze_ascales()`.

## Fix

* `torch.cuda.empty_cache()` + `reset_peak_memory_stats()` **after** `enable_fp8_linears`, with a
  log line reporting allocated **and** reserved.
* on-device amax accumulation (no per-call sync).

## Result (200 steps, 107,649 tokens, same recipe; on-card peak sampled every 2 s)

| build | precision / layout | on-card peak | torch peak | post-quant allocated | minutes |
|---|---|---:|---:|---:|---:|
| wheel | bf16 | 26.39 GiB | 24.8 GB | — | 3.16 |
| wheel | fp8 dual-copy | **27.08 GiB** | 25.0 GB | 22.32 GiB | **2.95** |
| fork | bf16 | 26.25 GiB | 24.8 GB | — | 18.28 |
| fork | fp8 dual-copy | 26.68 GiB | 25.0 GB | 22.39 GiB | — |
| fork | fp8 single-copy, **before fix** | 25.62 GiB | 22.8 GB | 12.17 GiB | 4.17 |
| **fork** | **fp8 single-copy, fixed** | **17.77 GiB** | 16.7 GB | 12.24 GiB | 4.00 |

**peak 25.62 -> 17.77 GiB (-7.85 GiB) from the fix alone; -8.48 GiB versus bf16.**

Note the stock wheel gets *worse* with dual-copy fp8 (27.08 vs 26.39 bf16): 2 bytes/param of fp8
plus the transient is strictly more than bf16. Only the patched single-copy path saves memory, and
only after the transient is released.

---

# M. Making the patched build competitive: 18.71 GiB AND faster than bf16 (2026-12-13)

## Why the fork was slow, and it was not the patch

| | wheel | fork (from source) |
|---|---|---|
| bf16 gate 15360x3840 | **1.013 ms** | **13.924 ms** (13.7x slower) |
| bf16 down 3840x15360 | 0.922 ms | 14.691 ms |
| fp8 gate (NT) | 0.568 ms | **0.527 ms** (at parity) |

The wheel **bundles its own tuned BLAS**: `torch/lib/librocblas.so`, `libhipblaslt.so`, and
`rocblas/library` + `hipblaslt/library` with gfx1201 Tensile kernels. The from-source build links
the system `/opt/rocm` rocBLAS, whose gfx1201 Tensile set is a
`..._fallback_gfx1201.dat` — fallback kernels only. Preloading the wheel's `librocblas.so` fails
with `undefined symbol: rocblas_set_batch_alpha_stride` (ABI skew: wheel is `+rocm7.2`, system
SDK is 10.1). `ROCBLAS_TENSILE_LIBPATH` had no effect; TunableOp tuning gained 0.7 %.

**Consequence:** on this build every *bf16* GEMM runs on fallback kernels, so any bf16-flavoured
work in the step dominates. That is why profiling still showed `aten::mm` at 20.4 % (24.6 s) in
an "FP8" run — it was `lm_head` (262 144 vocab), the largest single GEMM in the model, left in bf16.

## The three changes that got there

1. **Quantise `lm_head`** into its own fp8 copy (+0.94 GiB). `lm_head` forward is 1024x3840x262144,
   and on fallback rocBLAS it cost ~490 ms/step. Its own fp8 buffer is required because
   `embed_tokens` is tied and must stay bf16 (it is a lookup, not a GEMM).
2. **Freeze the activation scale**, with **separate forward and backward scales**. A single shared
   scale calibrated to the backward range gave `skipped_batches: 204` and loss 2.45 vs bf16's 0.35 —
   forward activations are O(10), gradients O(1e-3). Two scales: 0 skipped, loss tracks bf16.
3. **The 3-line guard patch** (already validated) so one fp8 weight serves both products.

## Result — full 2000 samples, same data/seed/recipe, 0 skipped

| config | training-peak on-card | 2000-step wall | vs bf16 wheel | tok/s | MCC (n=2099) |
|---|---:|---:|---:|---:|---:|
| **bf16 (wheel)** | 26.39 GiB | **31.64 min** | 1.000x | 569 | **0.6593** |
| **fork fp8 single-copy + lm_head, frozen scales** | **18.71 GiB** | **30.27 min** | **1.045x** | 596 | 0.6295 |
| fork fp8 single-copy + lm_head, dynamic scales | ~18.7 GiB | 31.8 min (proj.) | ~1.00x | 563 | not run |

**-7.68 GiB (-29 %) and 1.045x faster than bf16**, with the metric deltas inside the
pre-registered gate: dMCC -0.0298 (limit 0.03), dAUC -0.0087 (limit 0.02), dF1 -0.0195,
dAcc -0.0158. MCC is marginal — single seed, and the wheel's own fp8 run scored +0.0025.

## Honest caveats

* Part of the 1.045x is the fork being *bad at bf16*, not fp8 being good: routing `lm_head` around
  fallback rocBLAS is a fork-specific win. On the wheel, `lm_head` fp8 is worth ~3-4 %, not ~30 %.
* The frozen per-tensor scale is coarse by construction (gemma has genuine massive activations;
  steady-state amax is 5568, so the frozen scale is 16.0). Recalibrating after the warmup was tried
  and does not help — the outliers are real. Per-row scaling would fix accuracy but forces the
  RowWise kernel (1.27x vs 1.72x on gfx1201), i.e. it trades the speed back.
* Dynamic scaling costs 3.5 % (3.18 vs 3.07 min per 200 steps) and is the safer default.
