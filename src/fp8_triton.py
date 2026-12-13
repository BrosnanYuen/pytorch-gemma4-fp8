"""FP8 (E4M3) W8A8 linears for a frozen trunk, as fused Triton kernels on gfx1201.

Why this replaces the `_scaled_mm` version in `fp8_linear.py`:

  1. **One weight copy, not two.** `torch._scaled_mm` only accepts B contiguous along
     the contraction dim, so the forward (contract over K) and the dgrad (contract over
     N) need W in two different layouts -- 2 bytes/param, i.e. *identical* to bf16 and
     therefore no VRAM saving at all. A kernel that indexes W[n,k] explicitly serves
     both products from a single (N,K) buffer: 1 byte/param.
  2. **No separate quantisation pass.** The activation scale is computed and applied
     inside the GEMM kernel (or in a 13 us row-quantiser), instead of an amax + divide
     + cast trilogy costing 0.036-0.108 ms per call.
  3. **Per-output-channel weight scales are free here**, so accuracy does not have to
     trade against speed (TensorWise was only needed to get the fast cuBLASLt path).

Layouts:
    x    (M, K) bf16          x8 (M, K) fp8         sx (M,)   per-row act scale
    W    (N, K) fp8           sw (N,)               per-output-channel weight scale
    y    (M, N) bf16          y[m,n] = sum_k x[m,k]*W[n,k] * sx[m]*sw[n]
    dy   (M, N) bf16          dx[m,k] = sum_n dy[m,n]*W[n,k] * sd[m]*sw[n]
    dx   (M, K) bf16

Both GEMMs read the same `W` buffer. That is the whole point.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

E4M3_MAX = 448.0
_E4M3 = triton.language.constexpr(448.0)


# --------------------------------------------------------------------------- kernels


@triton.jit
def _quant_rows_kernel(X, X8, S, M, K, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    """Per-row abs-max -> scale -> e4m3. One program handles BLOCK_M rows x all K."""
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    rmask = rows < M
    amax = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        cols = k0 + tl.arange(0, BLOCK_K)
        cmask = cols < K
        x = tl.load(X + rows[:, None] * K + cols[None, :],
                    mask=rmask[:, None] & cmask[None, :], other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(x), axis=1))
    s = tl.maximum(amax, 1e-8) / _E4M3
    tl.store(S + rows, s, mask=rmask)
    for k0 in range(0, K, BLOCK_K):
        cols = k0 + tl.arange(0, BLOCK_K)
        cmask = cols < K
        m = rmask[:, None] & cmask[None, :]
        x = tl.load(X + rows[:, None] * K + cols[None, :], mask=m, other=0.0).to(tl.float32)
        q = tl.clamp(x / s[:, None], -_E4M3, _E4M3).to(tl.float8e4nv)
        tl.store(X8 + rows[:, None] * K + cols[None, :], q, mask=m)


@triton.jit
def _quant_rows_scaled_kernel(X, SW, X8, S, M, K, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    """Quantise (x * SW[col]) per row. Folding a per-column scale in here keeps the
    dgrad dot fp8 x fp8 -- mixing fp8 with f32 inside tl.dot is unsupported on HIP."""
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    rmask = rows < M
    amax = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        cols = k0 + tl.arange(0, BLOCK_K)
        cmask = cols < K
        m = rmask[:, None] & cmask[None, :]
        x = tl.load(X + rows[:, None] * K + cols[None, :], mask=m, other=0.0).to(tl.float32)
        sw = tl.load(SW + cols, mask=cmask, other=1.0)
        amax = tl.maximum(amax, tl.max(tl.abs(x * sw[None, :]), axis=1))
    s = tl.maximum(amax, 1e-8) / _E4M3
    tl.store(S + rows, s, mask=rmask)
    for k0 in range(0, K, BLOCK_K):
        cols = k0 + tl.arange(0, BLOCK_K)
        cmask = cols < K
        m = rmask[:, None] & cmask[None, :]
        x = tl.load(X + rows[:, None] * K + cols[None, :], mask=m, other=0.0).to(tl.float32)
        sw = tl.load(SW + cols, mask=cmask, other=1.0)
        q = tl.clamp(x * sw[None, :] / s[:, None], -_E4M3, _E4M3).to(tl.float8e4nv)
        tl.store(X8 + rows[:, None] * K + cols[None, :], q, mask=m)


@triton.jit
def _gemm_fwd_kernel(X8, SX, W, SW, Y, M, N, K,
                     stride_xm, stride_xk, stride_wn, stride_wk, stride_ym, stride_yn,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """y[m,n] = sum_k x8[m,k] * W[n,k] * sx[m] * sw[n]"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    mmask = rm < M
    nmask = rn < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        kmask = rk < K
        a = tl.load(X8 + rm[:, None] * stride_xm + rk[None, :] * stride_xk,
                    mask=mmask[:, None] & kmask[None, :], other=0.0)
        b = tl.load(W + rn[:, None] * stride_wn + rk[None, :] * stride_wk,
                    mask=nmask[:, None] & kmask[None, :], other=0.0)
        acc += tl.dot(a, tl.trans(b))
    sx = tl.load(SX + rm, mask=mmask, other=1.0)
    sw = tl.load(SW + rn, mask=nmask, other=1.0)
    out = acc * sx[:, None] * sw[None, :]
    tl.store(Y + rm[:, None] * stride_ym + rn[None, :] * stride_yn,
             out.to(tl.bfloat16), mask=mmask[:, None] & nmask[None, :])


@triton.jit
def _gemm_dx_kernel(DY8, SD, W, DX, M, N, K,
                    stride_dym, stride_dyn, stride_wn, stride_wk,
                    stride_dxm, stride_dxk,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """dx[m,k] = sum_n dy8[m,n] * W[n,k] * sd[m] * sw[n]   (same W buffer)"""
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rk = pid_k * BK + tl.arange(0, BK)
    mmask = rm < M
    kmask = rk < K
    acc = tl.zeros((BM, BK), dtype=tl.float32)
    for n0 in range(0, N, BN):
        rn = n0 + tl.arange(0, BN)
        nmask = rn < N
        a = tl.load(DY8 + rm[:, None] * stride_dym + rn[None, :] * stride_dyn,
                    mask=mmask[:, None] & nmask[None, :], other=0.0)
        b = tl.load(W + rn[:, None] * stride_wn + rk[None, :] * stride_wk,
                    mask=nmask[:, None] & kmask[None, :], other=0.0)
        acc += tl.dot(a, b)
    sd = tl.load(SD + rm, mask=mmask, other=1.0)
    out = acc * sd[:, None]
    tl.store(DX + rm[:, None] * stride_dxm + rk[None, :] * stride_dxk,
             out.to(tl.bfloat16), mask=mmask[:, None] & kmask[None, :])


# --------------------------------------------------------------------------- wrappers

_CFG = dict(BM=64, BN=128, BK=64)


def quant_rows(x: torch.Tensor):
    """bf16 (M,K) -> (fp8 (M,K), fp32 scale (M,))"""
    x = x.contiguous()
    M, K = x.shape
    x8 = torch.empty((M, K), device=x.device, dtype=torch.float8_e4m3fn)
    s = torch.empty((M,), device=x.device, dtype=torch.float32)
    _quant_rows_kernel[(triton.cdiv(M, 32),)](x, x8, s, M, K, BLOCK_M=32, BLOCK_K=128)
    return x8, s


def quant_rows_scaled(x: torch.Tensor, sw: torch.Tensor):
    """bf16 (M,K) -> (fp8 (M,K), fp32 (M,)) of (x * sw[col]), folded per row."""
    x = x.contiguous()
    M, K = x.shape
    x8 = torch.empty((M, K), device=x.device, dtype=torch.float8_e4m3fn)
    s = torch.empty((M,), device=x.device, dtype=torch.float32)
    _quant_rows_scaled_kernel[(triton.cdiv(M, 32),)](x, sw, x8, s, M, K,
                                                    BLOCK_M=32, BLOCK_K=128)
    return x8, s


def gemm_fwd(x8, sx, wq, sw, out_dtype=torch.bfloat16):
    M, K = x8.shape
    N = wq.shape[0]
    y = torch.empty((M, N), device=x8.device, dtype=out_dtype)
    grid = (triton.cdiv(M, _CFG["BM"]), triton.cdiv(N, _CFG["BN"]))
    _gemm_fwd_kernel[grid](
        x8, sx, wq, sw, y, M, N, K,
        x8.stride(0), x8.stride(1), wq.stride(0), wq.stride(1), y.stride(0), y.stride(1),
        **_CFG)
    return y


def gemm_dx(dy8, sd, wq, K, out_dtype=torch.bfloat16):
    M, N = dy8.shape
    dx = torch.empty((M, K), device=dy8.device, dtype=out_dtype)
    grid = (triton.cdiv(M, _CFG["BM"]), triton.cdiv(K, _CFG["BK"]))
    _gemm_dx_kernel[grid](
        dy8, sd, wq, dx, M, N, K,
        dy8.stride(0), dy8.stride(1), wq.stride(0), wq.stride(1),
        dx.stride(0), dx.stride(1),
        **_CFG)
    return dx


# --------------------------------------------------------------------------- autograd


class _Fp8Triton(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, wq, sw):
        x2 = x.reshape(-1, x.shape[-1])
        x8, sx = quant_rows(x2)
        y = gemm_fwd(x8, sx, wq, sw)
        ctx.save_for_backward(sx, wq, sw)
        ctx.shape = x.shape
        ctx.k = x2.shape[1]
        return y.reshape(*x.shape[:-1], y.shape[-1])

    @staticmethod
    def backward(ctx, dy):
        sx, wq, sw = ctx.saved_tensors
        dy2 = dy.reshape(-1, dy.shape[-1])
        # fold the per-output-channel weight scale into dy (exact):
        #   dx[m,k] = sum_n dy[m,n] W[n,k] sw[n] = sum_n (dy[m,n] sw[n]) W[n,k]
        dy8, sd = quant_rows_scaled(dy2, sw)
        dx = gemm_dx(dy8, sd, wq, ctx.k)
        return dx.reshape(ctx.shape), None, None


# --------------------------------------------------------------------------- module


@torch.no_grad()
def quantize_weight_triton(w: torch.Tensor):
    """(N,K) bf16 -> (wq fp8 (N,K), sw fp32 (N,))  -- per-output-channel, ONE copy."""
    wf = w.to(torch.float32)
    sw = (wf.abs().amax(dim=1).clamp_min(1e-8) / E4M3_MAX)
    wq = (wf / sw[:, None]).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    return wq, sw


def _fwd(self, x):
    w = self.weight
    if w.dtype != torch.float8_e4m3fn:
        return torch.nn.functional.linear(x, w, self.bias)
    y = _Fp8Triton.apply(x, w, self._sw)
    if self.bias is not None:
        y = y + self.bias
    return y


@torch.no_grad()
def _install(lin, free_base: bool):
    import types
    w = lin.weight
    n, k = w.shape
    wq, sw = quantize_weight_triton(w)
    rel = float(((wq.float() * sw[:, None]) - w.float()).norm() / w.float().norm())
    lin.weight = torch.nn.Parameter(wq, requires_grad=False)
    lin._sw = torch.nn.Parameter(sw, requires_grad=False)
    lin.forward = types.MethodType(_fwd, lin)
    if free_base:
        del w
    return dict(out=n, in_=k, rel_err=rel)


def enable_fp8_triton(model, free_base=True, verbose=True,
                      plain_patterns=("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")):
    from peft.tuners.lora.layer import Linear as LoraLinear
    stats, seen = [], set()
    for name, mod in model.named_modules():
        if isinstance(mod, LoraLinear):
            base = getattr(mod, "base_layer", None)
            if isinstance(base, torch.nn.Linear) and id(base) not in seen:
                st = _install(base, free_base); st["name"] = name
                stats.append(st); seen.add(id(base))
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and id(mod) not in seen and \
                any(p in name for p in plain_patterns):
            st = _install(mod, free_base); st["name"] = name + " (plain)"
            stats.append(st); seen.add(id(mod))
    if not stats:
        raise RuntimeError("no linears matched")
    rels = [s["rel_err"] for s in stats]
    nparam = sum(s["out"] * s["in_"] for s in stats)
    if verbose:
        # ONE copy of W at 1 byte/param
        print(f"[fp8-triton] {len(stats)} linears | weight rel-err mean "
              f"{sum(rels)/len(rels):.4f} max {max(rels):.4f} | "
              f"resident {nparam/2**30:.2f} GiB (bf16 would be {2*nparam/2**30:.2f} GiB)")
    return dict(n=len(stats), rel_mean=sum(rels) / len(rels), rel_max=max(rels),
                gib=nparam / 2**30, stats=stats)
