#!/usr/bin/env python3
"""Validate the FP8 path before trusting it in a training run.

Answers, in order:
  1. does torch._scaled_mm accept per-row A scales and per-column B scales on gfx1201?
  2. is the numerics sane at the exact shapes gemma-4-12B uses?
  3. how much faster is the fp8 matmul than bf16, per real shape (M=1024 tokens)?
  4. does the custom autograd Function give gradients that match bf16?

Usage:
  .venv/bin/python scripts/fp8_validate.py --device cuda:0
  .venv/bin/python scripts/fp8_validate.py --bench-only --fast-accum
"""
import argparse
import os
import sys
import time

# expandable_segments returns uninitialised memory on this build (see SPEEDLOG) -- leave default
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import torch
import torch.nn.functional as F

import fp8_linear as FL

# gemma-4-12B-it projections, (N, K) = (out, in)
SHAPES = [
    ("q_proj", 4096, 3840),
    ("k_proj", 2048, 3840),
    ("v_proj", 2048, 3840),
    ("o_proj", 3840, 4096),
    ("gate_proj", 15360, 3840),
    ("up_proj", 15360, 3840),
    ("down_proj", 3840, 15360),
]


def bench(fn, iters=10, warmup=3):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--tokens", type=int, default=1024, help="M: tokens per step")
    ap.add_argument("--fast-accum", action="store_true")
    ap.add_argument("--fast-cast", action="store_true")
    ap.add_argument("--bench-only", action="store_true")
    ap.add_argument("--bench-iters", type=int, default=10)
    ap.add_argument("--scale-mode", default="tensor", choices=["tensor", "row"])
    ap.add_argument("--no-group-cache", dest="group_cache", action="store_false")
    args = ap.parse_args()

    FL.set_options(fast_accum=args.fast_accum, exact_cast=not args.fast_cast,
                   scale_mode=args.scale_mode, group_cache=args.group_cache)
    d = args.device
    torch.manual_seed(0)
    print(f"torch {torch.__version__} hip {torch.version.hip} | "
          f"{torch.cuda.get_device_name(0)} {torch.cuda.get_device_properties(0).gcnArchName}")
    print(f"fast_accum={args.fast_accum} exact_cast={not args.fast_cast} tokens={args.tokens}")

    if not args.bench_only:
        print("\n=== 1. numerics on a realistic shape ===")
        for name, N, K in [("gate_proj", 15360, 3840), ("q_proj", 4096, 3840)]:
            M = args.tokens
            x = (torch.randn(M, K, device=d, dtype=torch.bfloat16) * 0.5)
            w = torch.randn(N, K, device=d, dtype=torch.bfloat16) / K**0.5
            ref = F.linear(x, w)
            wq, wscale, wq_kn, wscale_k = FL.quantize_weight(w)
            x8, s_ = FL._quant_act(x)
            y = FL._Fp8Matmul.apply(x, x8, s_, wq, wscale, wq_kn, wscale_k)
            rel = float((y - ref).norm() / ref.norm())
            cos = float(F.cosine_similarity(y.flatten(), ref.flatten(), dim=0))
            dw_rel, dw_cos = FL.quant_error(w, wq, wscale)
            print(f"  {name:10s} {N}x{K}  fwd rel {rel:.4f} cos {cos:.6f} | "
                  f"weight rel {dw_rel:.4f} cos {dw_cos:.6f}")
            del x, w, ref, y, wq, wq_kn
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

        print("\n=== 2. gradient check (dgrad) ===")
        M, N, K = 256, 2048, 3840
        x = torch.randn(M, K, device=d, dtype=torch.bfloat16, requires_grad=True)
        w = torch.randn(N, K, device=d, dtype=torch.bfloat16) / K**0.5
        ref = F.linear(x, w)
        g = torch.randn_like(ref)
        ref_dx, = torch.autograd.grad(ref, x, g)
        wq, wscale, wq_kn, wscale_k = FL.quantize_weight(w)
        x8, s_ = FL._quant_act(x)
        y = FL._Fp8Matmul.apply(x, x8, s_, wq, wscale, wq_kn, wscale_k)
        dx, = torch.autograd.grad(y, x, g)
        print(f"  dgrad rel {float((dx-ref_dx).norm()/ref_dx.norm()):.4f} | "
              f"cos {float(F.cosine_similarity(dx.flatten(), ref_dx.flatten(), dim=0)):.6f}")
        del x, w, ref, g, ref_dx, dx
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    print(f"\n=== 3. throughput per real shape (M={args.tokens}) ===")
    print("    fp8_gemm = pre-quantised activations (no scaling cost, the ceiling)")
    print("    fp8_full = scaling + cast included (what training pays; group cache on)")
    tot_b = tot_g = tot_f = 0.0
    print(f"{'proj':10s} {'N':>6s} {'K':>6s} {'bf16 ms':>8s} {'fp8gemm':>8s} {'fp8full':>8s} "
          f"{'g/bf16':>7s} {'f/bf16':>7s} {'bf16 TF':>8s} {'fp8 TF':>8s}")
    for name, N, K in SHAPES:
        M = args.tokens
        x = torch.randn(M, K, device=d, dtype=torch.bfloat16)
        w = torch.randn(N, K, device=d, dtype=torch.bfloat16) / K**0.5
        wq, wscale, wq_kn, wscale_k = FL.quantize_weight(w)
        x8s, s = FL._quant_act(x)
        t_b = bench(lambda: F.linear(x, w), iters=args.bench_iters)
        t_g = bench(lambda: torch._scaled_mm(x8s, wq.t(), scale_a=s, scale_b=wscale.unsqueeze(0),
                                            out_dtype=torch.bfloat16), iters=args.bench_iters)
        t_f = bench(lambda: FL._Fp8Matmul.apply(x, x8s, s, wq, wscale, wq_kn, wscale_k), iters=args.bench_iters)
        fl = 2 * M * N * K
        tot_b += t_b; tot_g += t_g; tot_f += t_f
        print(f"{name:10s} {N:6d} {K:6d} {t_b*1e3:8.2f} {t_g*1e3:8.2f} {t_f*1e3:8.2f} "
              f"{t_b/t_g:6.2f}x {t_b/t_f:6.2f}x {fl/t_b/1e12:8.1f} {fl/t_g/1e12:8.1f}")
        del x, w, wq, wq_kn, x8s, s
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    print(f"\n  one layer (7 projs, M={args.tokens}): bf16 {tot_b*1e3:.2f} ms | "
          f"fp8 gemm-only {tot_g*1e3:.2f} ms ({tot_b/tot_g:.2f}x) | "
          f"fp8 full {tot_f*1e3:.2f} ms ({tot_b/tot_f:.2f}x)")
    print(f"  x48 layers: bf16 {tot_b*48*1e3:.1f} ms -> gemm-only {tot_g*48*1e3:.1f} ms "
          f"-> full {tot_f*48*1e3:.1f} ms")
    for lbl, t in (("gemm-only", tot_g), ("full", tot_f)):
        print(f"  Amdahl @970 ms step ({lbl}): {970/(970 - tot_b*48*1e3 + t*48*1e3):.2f}x")


if __name__ == "__main__":
    main()
