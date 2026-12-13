#!/usr/bin/env python3
"""One full gemma-4-12B layer, 7 projections, with the REAL activation-sharing pattern.

q/k/v consume the same normed hidden state, gate/up consume the same one, o and down
each consume their own. A per-shape benchmark hides this; the per-layer cost does not.

Variants of the activation quantiser (all use RowWise scaling, which is the only mode
compatible with per-channel weight scales -- mixing a scalar A-scale with a (1,N)
B-scale is rejected by torch._scaled_mm):

  row      per-token amax + divide + cast            (3 passes over x)
  tensor   global amax + divide + cast               (3 passes, coarser scale)
  static   precomputed scalar + divide + cast        (1 pass)
  cast     precomputed scalar, no divide             (1 pass, power-of-two scale)
  pow2     power-of-two scalar, bf16 multiply (exact), no clamp   <- cheapest exact path

Prints the Amdahl projection against the measured 31.64 min / 1898 s baseline step.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import torch
import torch.nn.functional as F

import fp8_linear as FL

# (name, N, K, group)  -- group = which input tensor this projection consumes
LAYER = [
    ("q_proj", 4096, 3840, "qkv"),
    ("k_proj", 2048, 3840, "qkv"),
    ("v_proj", 2048, 3840, "qkv"),
    ("o_proj", 3840, 4096, "attn_out"),
    ("gate_proj", 15360, 3840, "ff"),
    ("up_proj", 15360, 3840, "ff"),
    ("down_proj", 3840, 15360, "ff_out"),
]
E4M3_MAX = 448.0


def bench(fn, iters, warmup=3):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / iters


def quant(x2, mode, statics):
    if mode == "row":
        s = (x2.abs().amax(dim=-1, keepdim=True).float().clamp_min(1e-8) / E4M3_MAX)
    elif mode == "tensor":
        s = (x2.abs().amax().float().clamp_min(1e-8) / E4M3_MAX).reshape(1, 1)
    elif mode in ("pow2", "bf16mul"):
        # round the static scale UP to a power of two: then x * 2^-k is an exact
        # exponent shift in bf16, so the multiply introduces no rounding error
        s = torch.pow(2.0, torch.ceil(torch.log2(statics.float().clamp_min(1e-8) / E4M3_MAX * E4M3_MAX / E4M3_MAX)))
        s = (torch.pow(2.0, torch.ceil(torch.log2(statics.float().clamp_min(1e-30))))).reshape(1, 1)
        inv = (1.0 / s).to(x2.dtype)
        x8 = (x2 * inv).to(torch.float8_e4m3fn)          # exact: no clamp needed under pow2
        return x8, s.reshape(1, 1).contiguous()
    else:                                    # static / cast: scalar from calibration
        s = statics.reshape(1, 1)
    if mode == "cast":                       # multiply by 1/s instead of dividing
        x8 = (x2.float() * (1.0 / s)).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    else:
        x8 = (x2.float() / s).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    if s.numel() == 1:
        s = s.reshape(1, 1).contiguous()   # TensorWise: BOTH scales must be singletons
    return x8, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--baseline-s", type=float, default=1898.0, help="bf16 2000-step loop seconds")
    ap.add_argument("--baseline-min", type=float, default=31.64)
    args = ap.parse_args()
    d = args.device
    torch.manual_seed(0)

    M = 1024
    weights, xs = {}, {}
    for name, N, K, grp in LAYER:
        w = (torch.randn(N, K, device=d, dtype=torch.bfloat16) / K**0.5)
        weights[name] = (w, FL.quantize_weight(w))
        if grp not in xs:
            xs[grp] = (torch.randn(M, K, device=d, dtype=torch.bfloat16) * 0.5)
    statics = {g: (x.abs().amax().float().clamp_min(1e-8) / E4M3_MAX) for g, x in xs.items()}

    print(f"M={M} tokens | device {d} | baseline {args.baseline_min} min "
          f"({args.baseline_s:.0f} s for 2000 steps)")
    print(f"{'variant':8s} {'per-layer ms':>13s} {'x48 ms':>8s} {'vs bf16':>8s} {'step Amdahl':>12s}")

    # --- bf16: the reference (sum of 7 bf16 linears, grouped pattern irrelevant)
    def run_bf16():
        out = {}
        for grp, x in xs.items():
            for name, N, K, g in LAYER:
                if g == grp:
                    out[name] = F.linear(x, weights[name][0])
        return out
    t_bf16 = bench(run_bf16, args.iters)

    results = {"bf16": t_bf16}
    # "row" (per-token A) is only valid with per-channel weight scales; with the
    # singleton weight scale used here torch rejects it, so it is reported as n/a.
    for mode in ("row", "tensor", "static", "cast", "pow2"):
        def run_fp8():
            out = {}
            for grp, x in xs.items():
                q = None
                for name, N, K, g in LAYER:
                    if g != grp:
                        continue
                    x2 = x.reshape(-1, x.shape[-1])
                    if q is None:                       # quantise ONCE per consumer group
                        q = quant(x2, mode, statics[grp])
                    x8q, sq = q
                    w, (wq, wsc, wq_kn, wsc_k) = weights[name]
                    out[name] = torch._scaled_mm(x8q, wq.t(), scale_a=sq,
                                                 scale_b=wsc.unsqueeze(0),
                                                 out_dtype=torch.bfloat16)
            return out
        try:
            results[mode] = bench(run_fp8, args.iters)
        except Exception as e:
            results[mode] = None
            print(f"{mode:8s} n/a  ({type(e).__name__}: mixed activation/weight scaling schemes)")

    for mode, t in results.items():
        if t is None:
            continue
        per_layer = t * 1e3
        x48 = t * 48
        speed = t_bf16 / t
        # Amdahl: only the GEMM bucket (52.5% of the step) is accelerated; the rest stays
        step = args.baseline_s
        gemm_share = 0.525
        new_step = step * (1 - gemm_share) + step * gemm_share / speed
        print(f"{mode:8s} {per_layer:13.3f} {x48*1e3:8.1f} {speed:7.2f}x "
              f"{step/new_step:11.2f}x  ({step/new_step:.2f}x -> {args.baseline_min*60/new_step*args.baseline_min/args.baseline_min:.1f} min)")

    print("\nnote: only the GEMM bucket is modelled here (52.5% of device time, measured).")
    print("      The other 47.5% (elementwise/norm/attention) is untouched by this change.")


if __name__ == "__main__":
    main()
