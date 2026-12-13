# Applying the patches

Target: upstream PyTorch **v2.14.1** (the pairing that matches a `2.14.1+rocmX` wheel).

```bash
cd pytorch
git checkout v2.14.1
git submodule update --init --recursive --depth 1
git apply /path/to/0001-scaledblas-rowmajor-mat2-rocm.patch
git apply /path/to/0002-loadhip-hipfile-optional.patch
```

## 0001 — allow a row-major `mat2` in `_scaled_mm` on ROCm

**File:** `aten/src/ATen/native/cuda/ScaledBlas.cpp` · **size:** +6/−1

**Problem.** `_scaled_mm` rejects a row-major `mat2`:

```
RuntimeError: Only multiplication of row-major and column-major matrices is supported by cuBLASLt
```

The guard is intended for H100, where only `transa='t', transb='n'` is available. It is applied
whenever `scaled_mm_arch_allowed(sm90_only=true)`, which on ROCm returns true for
`gfx942`, `gfx1200`, `gfx1201`, `gfx950`, `gfx1250` (see `ScaledBlasDeviceUtils.cpp`).

**But the ROCm path already supports every permutation.** `_tunable_scaled_gemm_rocm` dispatches on
`args.transa`/`args.transb` to four separate `TypedGemm` instantiations
(`BlasOp::T/N` × `BlasOp::T/N`). The restriction is stale.

**Consequence of not patching.** A frozen FP8 weight must be stored twice — once for the forward
(contraction over K) and once for the dgrad (contraction over N) — because the two products need the
same matrix in opposite layouts. Two FP8 copies = 2 bytes/param = **the same footprint as bf16**,
so FP8 saves no memory at all. Measured: 20.30 GiB vs 10.15 GiB for the 328 quantised matrices.

**Fix.** Compile the guard out on ROCm. Verified: `dgrad rel 0.03784` vs the bf16 reference,
`post-quantise vram 22.32 → 12.17 GiB`.

**Cost.** The single-copy dgrad is ~18 % slower than the two-copy path on gfx1201
(q_proj 0.197 vs 0.166 ms), i.e. roughly 5 % on the whole step.

## 0002 — make `hipfile` optional (build fix, not a feature)

**File:** `cmake/public/LoadHIP.cmake` · **size:** +2/−1

ROCm ≥ 7.14 marks `hipfile` as `REQUIRED`. It is used only for GPUDirect Storage, never for GEMM.
A ROCm 10.1 install without `libhipfile-dev` cannot configure PyTorch otherwise. If your ROCm ships
hipfile, you do not need this patch.

## After patching: run hipify

```bash
python tools/amd_build/build_amd.py
```

Without it the build fails at `aten/src/ATen/hip/HIPConfig.h.in` (that directory is generated).
