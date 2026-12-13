# pytorch-gemma4-fp8

FP8 (E4M3) W8A8 LoRA training for **Gemma 4 12B** on **AMD RDNA4 (gfx1201, Radeon AI PRO R9700)**, with a 3-line PyTorch patch that halves FP8 weight residency.

This repository contains the code, the PyTorch patches, and the measured results from an investigation into whether FP8 can train faster than bf16 on a single 32 GB RDNA4 card. The honest headline: **FP8 gives ~1.08× and saves ~8 GiB — less than an Amdahl analysis of the GEMM share alone would suggest, for reasons documented below.**

---

## What is in here

```
patches/
  0001-scaledblas-rowmajor-mat2-rocm.patch   the only functional PyTorch change (3 lines + comment)
  0002-loadhip-hipfile-optional.patch        build fix for ROCm 10.1 without libhipfile-dev
  APPLY.md                                   how to apply, and what each patch does
src/
  fp8_linear.py        W8A8 linears for a frozen trunk: quantise, autograd, PEFT patch, self-test
  fp8_triton.py        hand-written Triton FP8 GEMM (kept because it LOST to Tensile: 0.89-0.97x)
  train_lora.py        the trainer, with --fp8* flags (shared code path with the bf16 baseline)
  prompts.py           prompt construction with the answer-span invariant
scripts/
  fp8_validate.py      numerics + per-shape throughput, both scaling modes
  fp8_layer_bench.py   one full layer, 7 projections, real activation-sharing pattern
  mem_probe.py         phase-by-phase memory accounting (this is what found the memory bug)
  blas_bench.py        is the installed rocBLAS tuned for this arch, or fallback?
results/
  eval_*.json          BenchVul n=2099 metrics, identical prompts + scorer across configs
  summary_*.json       training wall clock, tokens, skipped batches, grad-norm
  manifest_*.json      full config + torch/HIP/GPU + UTC timestamp per run
RESULTS.md             the write-up, with corrections issued after review
SPEEDLOG.md            every measurement in order, including the ones that lost
```

---

## Results (TitanVul 2,000-sample SFT → BenchVul n=2,099)

All rows: same data (`train2000.jsonl`, sha1 `896cd477…4209e90`), seed 42, LoRA r=8 α=16 on q/k/v/o,
lr 2e-5 cosine, seq 1024/max-code 900, bs 1 × grad-accum 4, one R9700.

| config | peak VRAM | 2000 steps | vs bf16 | tok/s | MCC | Acc | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bf16 (stock wheel) | 26.39 GiB | 31.64 min | 1.000× | 569 | 0.6593 | 0.8290 | 0.8231 | 0.8996 |
| fp8 dual-copy (stock wheel) | 27.08 GiB | 29.29 min | **1.080×** | 614 | 0.6618 | 0.8280 | 0.8157 | 0.9069 |
| fp8 single-copy + lm_head, frozen scales (patched) | **18.71 GiB** | 30.27 min | 1.045× | 596 | 0.6295 | 0.8132 | 0.8036 | 0.8909 |
| fp8 single-copy + lm_head, **dynamic** scales (patched) | **18.77 GiB** | 31.71 min | 0.998× | 566 | **0.6767** | **0.8366** | **0.8277** | **0.9079** |

No configuration is simultaneously fastest, most accurate and smallest. **frozen scales** buys 4.5 %
at a real accuracy cost; **dynamic scales** matches bf16's speed with the best metrics of the four.

---

## The PyTorch patch, and why it is 3 lines

`torch._scaled_mm` requires `mat2` to be column-major. A forward pass (contraction over K) and a
dgrad (contraction over N) therefore need the same frozen weight in **two different physical
layouts**. At 1 byte/param that is 2 bytes/param — *identical to bf16, with none of the saving*.

The restriction is inherited from the H100 path:

```c
if (scaled_mm_arch_allowed(/*sm90_only=*/true, ...))   // TRUE on gfx1200/gfx1201
  TORCH_CHECK(args.transa == 't' && args.transb == 'n', "...row-major and column-major...");
```

but ROCm's `_tunable_scaled_gemm_rocm` already instantiates **all four** `BlasOp` permutations
(`ScaledBlas.cpp`, the `TUNABLE_DISPATCH` arms). The guard is stale for ROCm, so patch 0001 compiles
it out there. With it, one FP8 buffer serves both products: **20.30 → 10.15 GiB of weights**,
**22.32 → 12.17 GiB allocated**.

---

## Build

Requires Linux, ROCm, a C++20 toolchain, ~40 GB disk and ~1 h.

```bash
git clone https://github.com/pytorch/pytorch.git && cd pytorch
git checkout v2.14.1                      # matches the shipped wheel's pairing
git submodule update --init --recursive --depth 1
git apply /path/to/pytorch_gemma4_fp8/patches/0001-scaledblas-rowmajor-mat2-rocm.patch
git apply /path/to/pytorch_gemma4_fp8/patches/0002-loadhip-hipfile-optional.patch

python tools/amd_build/build_amd.py       # generates aten/src/ATen/hip/ ; REQUIRED on v2.14.1

uv venv .venv && . .venv/bin/activate
uv pip install -r requirements.txt
ROCM_HOME=/opt/rocm PYTORCH_ROCM_ARCH=gfx1201 MAX_JOBS=$(nproc) \
  USE_ROCM=1 USE_CUDA=0 USE_DISTRIBUTED=0 BUILD_TEST=0 python setup.py develop
```

Verify the patch took effect:

```python
import torch
a = torch.zeros(16, 16, device='cuda', dtype=torch.float8_e4m3fn)
s = torch.ones(1, 1, device='cuda')
torch._scaled_mm(a, a, scale_a=s, scale_b=s, out_dtype=torch.bfloat16)   # stock build: raises
```

> **Build caveat, measured:** a from-source build links the *system* rocBLAS. If that rocBLAS has
> only fallback Tensile kernels for your arch — as `/opt/rocm` 10.1 does for gfx1201 — **bf16 GEMMs
> run 13.7× slower than AMD's shipped wheel**, which bundles tuned `librocblas.so`, `libhipblaslt.so`
> and their `library/*gfx1201*.dat`. The `+rocm7.2` wheel and a ROCm 10.1 system are ABI-incompatible,
> so you cannot graft one onto the other. Measure your build before drawing conclusions.

---

## Usage

```bash
python src/train_lora.py \
  --model google/gemma-4-12B-it --train train2000.jsonl --out runs/fp8 \
  --epochs 1 --max-len 1024 --max-code-tokens 900 --grad-accum 4 --batch-size 1 \
  --rank 8 --alpha 16 --lr 2e-5 --targets q_proj,k_proj,v_proj,o_proj --seed 42 \
  --fp8 --fp8-fast-accum --fp8-lm-head
```

| flag | effect |
|---|---|
| `--fp8` | W8A8 E4M3 on every frozen trunk linear (LoRA targets *and* the MLP) |
| `--fp8-lm-head` | +0.94 GiB: quantise the 262k-vocab head into its own FP8 copy (biggest single win on builds with fallback bf16 BLAS) |
| `--fp8-single-copy {auto,on,off}` | one weight buffer for both products (needs patch 0001); `auto` probes the build |
| `--fp8-freeze-after N` | freeze activation scales after N steps (delayed scaling). Costs ~4 % accuracy for 4.5 % speed — see RESULTS.md |
| `--fp8-calib-start N` | drop calibration maxima before step N |
| `--fp8-w-scale {tensor,channel}` | per-tensor (TensorWise kernel, 1.72×) vs per-channel (RowWise, 1.27×) |
| `--profile-steps N` | dump the top kernels by device time |

Design constraints that are not obvious, all measured:

* **LoRA freezes the trunk, so there is no weight-gradient GEMM.** That is the only reason W8A8 is
  safe here; full fine-tuning in FP8 needs FP8 master weights and is a different problem.
* **Two weight scales are required.** `_scaled_mm`'s `scale_b` addresses the *output* dim, so the
  forward needs a per-N scale and the dgrad a per-K one. Passing the forward scale to dgrad raises
  `Invalid scaling configuration`.
* **TensorWise beats RowWise 1.72× vs 1.27×** on real shapes (M=1024). Per-tensor weight scales cost
  nothing in accuracy on Gemma's weights: rel 0.0264 vs 0.0265, measured on four matrices.
* **Scale activations with a power of two** so `x * 2^-k` is an exact bf16 exponent shift: 0.036 ms
  vs 0.108 ms per quantisation, no clamp needed.
* **`expandable_segments:True` returns uninitialised memory** on this torch build. Reproducer in
  SPEEDLOG §A. Do not enable it.

---

## What did not work (kept in the repo on purpose)

* **A hand-written Triton FP8 GEMM** (`src/fp8_triton.py`): best of 8 tile configs reaches 0.89–0.97×
  bf16, while Tensile's FP8 kernels reach 1.58–1.77×. From-scratch kernels lose; the numbers are in
  SPEEDLOG §J.
* **A fused Triton quantiser**: 1.01× vs the three-kernel torch path — memory-bound, not launch-bound.
* **Batch 2 at constant effective batch**: 13 % *slower* (3.34 vs 2.96 min), because the GPU is
  already 99–100 % busy at bs 1 and activation memory doubles.
* **TunableOp tuning**: +0.7 %.
* **Preloading the wheel's tuned rocBLAS into the fork**: `undefined symbol` (ABI skew).

## License / provenance

The patches are against upstream PyTorch (BSD-3-Clause); the `src/` and `scripts/` code is the
author's. No model weights, datasets or tokens are included.
