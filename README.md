# pytorch-gemma4-fp8

**FP8 (E4M3) W8A8 LoRA training for Gemma 4 12B on AMD RDNA4 (gfx1201 · Radeon AI PRO R9700).**
One weight copy instead of two, via a 3-line PyTorch patch. **−7.6 GiB of VRAM (−29 %) at parity
speed with bf16**, and 5.8× faster than bf16 *on the same build*.

Everything below is measured on one R9700 (31.86 GiB), torch `2.14.1+rocm7.2` and a locally built
`2.14.1a0+git5c48869` (HIP 7.16, ROCm SDK 10.1), Python 3.13, Gemma 4 12B, TitanVul 2,000-sample SFT,
BenchVul n=2,099 evaluation. No number is quoted from a datasheet.

---

## Table of contents

1. [The result in one table](#1-the-result-in-one-table)
2. [Why FP8 training is possible at all here](#2-why-fp8-training-is-possible-at-all-here)
3. [How the FP8 dynamic code works](#3-how-the-fp8-dynamic-code-works)
4. [Why it uses less memory than bf16](#4-why-it-uses-less-memory-than-bf16)
5. [Why it is as fast as bf16](#5-why-it-is-as-fast-as-bf16)
6. [How this maps onto Gemma 4 12B specifically](#6-how-this-maps-onto-gemma-4-12b-specifically)
7. [Benchmarks: bf16 vs FP8 dynamic](#7-benchmarks-bf16-vs-fp8-dynamic)
8. [Reproduction](#8-reproduction)
9. [Failure modes and honest caveats](#9-failure-modes-and-honest-caveats)
10. [File map](#10-file-map)

---

## 1. The result in one table

TitanVul 2,000-sample SFT, seed 42, LoRA r=8 α=16 on q/k/v/o, lr 2e-5 cosine, seq 1024 / max-code
900, bs 1 × grad-accum 4, one R9700. Evaluated on BenchVul **n = 2,099** with an identical prompt file
and an identical scorer in every row.

| config | peak VRAM | 2,000 steps | vs bf16 (wheel) | tok/s | MCC | Accuracy | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **bf16** (shipped wheel) | 26.39 GiB | 31.64 min | 1.000× | 569 | 0.6593 | 0.8290 | 0.8231 | 0.8996 |
| **FP8 dynamic** (patched build) | **18.77 GiB** | **31.71 min** | **0.998×** | 568 | **0.6767** | **0.8366** | **0.8277** | **0.9079** |
| bf16 (patched build) | 26.25 GiB | 182.8 min | 0.17× | 98 | — | — | — | — |
| FP8 dual-copy (shipped wheel) | 27.08 GiB | 29.29 min | 1.080× | 614 | 0.6618 | 0.8280 | 0.8157 | 0.9069 |
| FP8 frozen-scale (patched) | 18.71 GiB | 30.27 min | 1.045× | 596 | 0.6295 | 0.8132 | 0.8036 | 0.8909 |

Three things to take from this table:

* **Memory: −7.62 GiB (−28.9 %)** against bf16, from 26.39 → 18.77 GiB.
* **Speed: parity with bf16 on AMD's wheel** (0.998×, i.e. 0.07 min apart over half an hour), and
  **5.76× faster than bf16 on the very build that runs it** (182.8 → 31.71 min). Both statements are
  true; §5.5 explains why they coexist and which one is the fair comparison.
* **Quality: equal or better** on all four metrics, with a slightly worse calibration
  (ECE 0.223 vs 0.200) — see §7.5.

---

## 2. Why FP8 training is possible at all here

Full FP8 fine-tuning is hard: the optimiser's master weights, gradient accumulators and loss scaling
all have to be FP8-safe, and the weight-gradient GEMM needs its own numerics. **We do not do that.**

LoRA freezes the base model. The 11.95 B trunk never receives a gradient — only the rank-16 adapters
(~10.7 M params) do. So the work through the trunk is:

| stage | what happens to the trunk | precision |
|---|---|---|
| forward | `y = x · Wᵀ` | FP8 × FP8 → FP32 accumulate |
| backward | **only** `dx = dy · W` (dgrad) — `dW` is never computed | FP8 × FP8 → FP32 accumulate |
| adapters | `y += B(A(x)) · α/r` | bf16, untouched |

That reduces the problem to *inference-grade weight quantisation* plus an FP8 dgrad. The hardest part
of FP8 training — keeping an FP8 weight consistent through an optimiser step that adds a delta to it —
simply never arises, because the weight is frozen for the whole run. This is the single reason the
approach is safe, and it is worth stating plainly: **this code cannot be adapted to full fine-tuning
by removing the LoRA line.**

---

## 3. How the FP8 dynamic code works

The whole path is `src/fp8_linear.py` (~330 lines) plus a `--fp8` flag in `src/train_lora.py`. There
are five moving parts: weight quantisation, activation quantisation, the matmul, the custom backward,
and the module patch that inserts it into a PEFT-wrapped model.

### 3.1 Weights — quantised once, offline, per-tensor

```python
s   = max|W| / 448                        # E4M3's largest finite value
Wq  = clamp(W / s, -448, 448).to(float8_e4m3fn)      # (N, K), 1 byte/param
```

`448` is not arbitrary: E4M3 has 4 exponent bits and 3 mantissa bits, so its normal range is
`2⁻⁶ … 448`. Everything is scaled so the largest weight lands exactly at the top of that range.

Three measured decisions sit inside those two lines:

* **Per-tensor, not per-channel.** On Gemma's weight matrices a single tensor scale costs *nothing*:
  relative Frobenius error `0.0264` per-tensor vs `0.0265` per-channel (cosine `0.99965`), verified on
  `layers.0.mlp.down_proj`, `layers.0.mlp.gate_proj`, `layers.24.self_attn.q_proj`,
  `layers.47.self_attn.o_proj`. Gemma has no per-channel outliers, which is why this works here and
  would not be safe to assume in general.
* Per-tensor matters because of the *kernel*: with singleton scales on both operands, `_scaled_mm`
  takes the **TensorWise** path. With a per-channel weight scale it must take **RowWise**, and on
  gfx1201 RowWise is dramatically slower (see §5.2). The accuracy-neutral choice is the fast one.
* **Quantise offline, not per step.** There is no weight gradient, so `Wq` is produced once at setup.
  Per-step cost: zero.

### 3.2 Activations — dynamic, per-tensor, power-of-two

```python
amax = |x|.amax()                          # one reduction over the activation tile
s    = 2 ** ceil(log2(amax / 448))         # rounded UP to a power of two
x8   = (x * (1/s).to(bf16)).to(float8_e4m3fn)
```

Two subtleties, both measured:

* **Rounding the scale up to a power of two makes the multiply exact.** Multiplying a bf16 value by
  `2⁻ᵏ` is an exponent-field decrement — no mantissa rounding. So the cast is the only lossy step and
  no clamp is needed (the scale is chosen so the max fits by construction). Cost: **0.036 ms** per
  1024×3840 tile, versus **0.108 ms** for the naive `fp32 divide → clamp → cast`. Three times cheaper,
  and bit-identical to a mathematically exact scaling.
* **The scale is recomputed every call** — that is what "dynamic" means. It adapts to each layer's
  actual activation magnitude rather than relying on a calibration constant.

The reduction is accumulated on-device into a CUDA scalar (`torch.maximum_(...)`) rather than converted
with `float()`. Calling `float()` on a CUDA tensor synchronises the host, and this code path runs
~600 times per training step (328 linears × forward+backward). That one sync was worth ~25 % of
throughput before it was removed.

### 3.3 The matmul — one call, and the two-scale trick

```python
y = torch._scaled_mm(x8, Wq.t(), scale_a=s_a, scale_b=s_w, out_dtype=bfloat16,
                     use_fast_accum=True)
```

`_scaled_mm(A, B)` computes `A @ B` and applies `scale_a` to A's rows and `scale_b` to B's columns —
with **A required to be row-major and B column-major**. `Wq.t()` is a transposed *view* of the
row-major `(N,K)` buffer: shape `(K,N)`, strides `(1,K)`, i.e. contiguous along K, which is exactly
"column-major". No copy is made.

`use_fast_accum=True` lets the kernel accumulate in reduced precision where the ISA allows it; at these
shapes the numerical effect was below the noise floor of the loss curve, so it stays on.

**The two-scale requirement** is the part that is easy to get wrong. `scale_b` addresses the *output*
dimension of the product. For the forward, the product is `(M,N)`, so a per-N weight scale fits. For
the backward, the product is `(M,K)` — N is the *contracted* dimension — so a per-N scale cannot ride
on `scale_b` at all, and torch rejects it with `Invalid scaling configuration`. In the per-tensor
configuration both directions share the same singleton, which is one more reason per-tensor is the
right choice here.

### 3.4 The backward — dgrad only, and where the patch comes in

```python
dx = torch._scaled_mm(dy8, Wq, scale_a=t, scale_b=s_w, ...)   # B = W itself, row-major
```

`dx[m,k] = Σₙ dy[m,n]·W[n,k]`. Logically B is `(N,K)`, and in its natural layout `Wq` **is** `(N,K)`
row-major. That is the whole point of the patch:

* **Unpatched torch** asserts `transa=='t' && transb=='n'` for arches including gfx1200/gfx1201, so B
  must be column-major. A row-major `(N,K)` B is rejected, and the only way to satisfy the forward
  *and* the backward is to keep **two physical copies of every weight** — `(N,K)` for the forward and
  `(K,N)` for the backward.
* **Patched torch** (patch `0001`) compiles that assertion out on ROCm. ROCm's
  `_tunable_scaled_gemm_rocm` already dispatches on `transa`/`transb` to four separate `TypedGemm`
  instantiations — all four permutations exist — so the assertion is stale. One buffer then serves
  both products.

`patches/0001-scaledblas-rowmajor-mat2-rocm.patch`:

```c
#ifndef USE_ROCM
  if (scaled_mm_arch_allowed(/*sm90_only=*/true, /*sm100_only=*/false)) {
    TORCH_CHECK(args.transa == 't' && args.transb == 'n', "...");
  }
#endif
```

Verified on the patched build: `dgrad rel 0.03784` versus the bf16 reference, and
`post-quantise vram 22.32 → 12.17 GiB`.

Cost of the single copy: the row-major-B permutation is ~18 % slower than the column-major one on
gfx1201 (`q_proj` dgrad 0.197 vs 0.166 ms), i.e. ~5 % of the step. That is the price of halving weight
memory, and §4 shows the trade is heavily in memory's favour.

### 3.5 The autograd Function

```python
class _Fp8Matmul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, x8, s, wq, wscale, wq_kn, wscale_k):
        y = torch._scaled_mm(x8, wq.t(), scale_a=s, scale_b=wscale, out_dtype=bf16)
        ctx.save_for_backward(x8, s, wq if wq_kn is None else wq_kn, wscale_k)
        ctx.no_copy = (wq_kn is None)          # single-copy build?
        ctx.shape = x.shape
        return y.reshape(*x.shape[:-1], y.shape[-1])

    @staticmethod
    def backward(ctx, dy):
        x8, s, w_dgrad, wscale_k = ctx.saved_tensors
        dy8, t = _quant_act(dy.reshape(-1, dy.shape[-1]), phase="bwd")
        mat2 = w_dgrad if ctx.no_copy else w_dgrad.t()
        dx = torch._scaled_mm(dy8, mat2, scale_a=t, scale_b=wscale_k, out_dtype=bf16)
        return dx.reshape(ctx.shape), None, None, None, None, None, None
```

Details that matter:

* **`x8` is saved, not `x`.** The quantised activation is 1 byte/element and the backward needs exactly
  that, so re-quantising in the backward would be wasted work. The bf16 `x` is still saved by the
  graph's own bookkeeping if earlier layers need it.
* **The weight is passed as an argument, not stashed on `ctx`.** `save_for_backward` wants tensors
  that are inputs or outputs of the function; an FP8 constant taken from the module would otherwise
  trip warnings or silent lifetime issues.
* **Returning 7 values** for 7 forward arguments (the weight and its scales are non-differentiable),
  which the engine checks strictly: `expected 7, got 5` is what you get when this drifts.
* **3-D inputs** (batch, sequence, hidden) are flattened to 2-D for the GEMM and reshaped back, so the
  same function serves attention, MLP and the LM head.

### 3.6 Inserting it into the model — patching `base_layer`

PEFT wraps a targeted `nn.Linear` as `lora.Linear`, whose forward is:

```python
result = self.base_layer(x)                    # <- we replace exactly this
result = result + lora_B(lora_A(dropout(x))) * scaling
```

So `enable_fp8_linears(model)` walks `named_modules()`, finds every `peft.tuners.lora.layer.Linear`,
and rebinds **`base_layer.forward`** to the FP8 implementation, replacing `base_layer.weight` with the
FP8 buffer. PEFT's LoRA maths, `save_pretrained`, adapter merging and `disable_adapters` all keep
working because nothing in PEFT changed.

Crucially it also patches **plain** `nn.Linear` modules for the MLP. LoRA targets are q/k/v/o, so
`mlp.{gate,up,down}_proj` are not wrapped by PEFT — and they carry ~79 % of the linear FLOPs. My first
version patched only the 184 LoRA linears and delivered **1.01×**; adding the 144 MLP linears took it
to 1.08×. 328 linears total.

### 3.7 Quantise once per consumer group

Inside a decoder layer, the same activation tensor feeds more than one projection:

```
q_proj, k_proj, v_proj  ←  the same post-RMSNorm hidden state
gate_proj, up_proj      ←  the same input
```

Quantising per projection would make 7 casts per layer when 4 suffice. A one-entry cache keyed on
**object identity** (`_LAST_X[0] is x`) returns the previous `x8` and scale:

```python
if _GROUP_CACHE and _LAST_X is not None and _LAST_X[0] is x:
    return _LAST_X[1], _LAST_X[2]
```

Identity (`is`) rather than `id()` matters: `id()` values are recycled after an object is freed, so a
new tensor could alias a cached one. Holding a strong reference to the single cached tensor makes
recycling impossible, and the entry is replaced on every miss, so at most one activation is retained.

### 3.8 The LM head, and tied embeddings

Gemma 4 12B **ties** `lm_head` to `embed_tokens` (`[262144, 3840]`, 1.0 B params). The embedding table
must stay bf16 — it is a row gather, not a GEMM, and an FP8 lookup would return garbage without a
dequantise. So `--fp8-lm-head` gives the head its **own** FP8 copy (+0.94 GiB) and patches
`lm_head.forward`, leaving `embed_tokens` alone.

Why bother: the LM head is the largest single GEMM per token in the model —
`1024 × 3840 × 262144` — and on the patched build, whose bf16 GEMM path is slow (§5.5), it was
**20.4 % of device time (24.6 s per 50 steps)**, i.e. ~490 ms/step. Quantising it moved throughput
from 449 → 583 tok/s.

### 3.9 "Dynamic" vs "frozen" scaling

Both are implemented; the difference is when the activation scale is computed.

| | dynamic (default) | frozen (`--fp8-freeze-after N`) |
|---|---|---|
| scale | recomputed every call from `\|x\|.amax()` | one global constant per phase, calibrated over the first N steps |
| per-step cost | one reduction per quantisation | nothing (`x·2⁻ᵏ` only) |
| adapts to outlier layers | yes | no |
| measured speed | 31.71 min / 568 tok/s | 30.27 min / 596 tok/s (+4.5 %) |
| measured MCC | **0.6767** | 0.6295 |

The frozen path needs **two** scales, one for forward activations and one for backward gradients,
because their magnitudes differ by orders of magnitude. My first implementation used one shared
constant calibrated to the backward range (amax 5600, so `s = 16`); forward activations around 30 then
mapped to ~1.9 in a 3-bit-mantissa format, and the run produced **`skipped_batches: 204`** with loss
2.45 versus bf16's 0.35. Splitting the scales fixed it — the frozen row in the table is the fixed
version, and it is still the least accurate of the four.

**Recommendation: use dynamic.** It is 4.5 % slower and clearly more accurate, and it needs no
calibration heuristics.

---

## 4. Why it uses less memory than bf16

### 4.1 The parameter accounting

Gemma 4 12B, from the safetensors header (11.97 B params, 22.28 GiB in bf16):

| component | params | bf16 | FP8 (one copy) | FP8 (two copies) |
|---|---:|---:|---:|---:|
| 328 trunk matrices (q/k/v/o + gate/up/down) | 10.9 B | 20.30 GiB | **10.15 GiB** | 20.30 GiB |
| `embed_tokens` (tied with `lm_head`) | 1.01 B | 1.88 GiB | 1.88 GiB (bf16) | 1.88 GiB |
| vision / audio towers | 0.05 B | 0.10 GiB | 0.10 GiB | 0.10 GiB |
| **weights total** | 11.97 B | **22.28 GiB** | **12.13 GiB** | **22.28 GiB** |
| + `lm_head` FP8 copy (`--fp8-lm-head`) | 1.01 B | — | +0.94 GiB | +0.94 GiB |
| **with head** | | 23.22 GiB | **13.07 GiB** | 23.22 GiB |

The two-copy column is the trap. **FP8 at 1 byte/param × 2 copies = 2 bytes/param = exactly bf16**, so
unpatched FP8 saves *nothing* on weights — which is precisely what was measured (22.32 GiB allocated
before and after quantisation in the dual-copy configuration).

With the patch: **22.32 → 12.17 GiB allocated**, a 10.15 GiB saving, plus 0.94 GiB for the head to make
the LM head fast, netting ~9.2 GiB of weight savings.

### 4.2 Why the peak is not 9 GiB lower: the quantisation transient

The first memory measurements looked wrong — the patched build reported a 25.6 GiB peak while holding
12.2 GiB of weights. `scripts/mem_probe.py` localised it by sampling at each phase:

| stage | allocated | reserved | peak |
|---|---:|---:|---:|
| after `from_pretrained` (bf16) | 22.28 | 22.29 | 22.28 |
| after LoRA wrap | 22.32 | 22.33 | 22.32 |
| **after FP8 quantisation** | **12.24** | **23.58** | **22.79** |
| after `torch.cuda.empty_cache()` | 12.24 | **13.01** | 22.79 |
| step 0, after forward | 13.63 | 14.06 | 13.63 |
| step 2, after backward | 13.36 | 18.02 | 16.67 |

Three separate facts:

1. The weights really do drop to 12.24 GiB.
2. **Training peaks at ~16.7 GiB allocated / ~18 GiB reserved** — nothing like 25.6.
3. The peak had been set **during quantisation**, while the bf16 weights *and* the FP32 temporaries
   from `quantize_weight` (`w.to(float32)` for a 15360×3840 matrix is 0.24 GB, doubled during the
   divide) were still alive; and the caching allocator kept the freed bf16 blocks, so `reserved` stayed
   at 23.58 GiB and `rocm-smi` reported that as the card's usage for the whole run.

The fix is two lines, applied right after quantisation:

```python
import gc; gc.collect()
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()
```

**25.62 → 17.77 GiB on-card (−7.85 GiB) from that change alone.** The remaining ~1 GiB of difference
to the 18.77 GiB figure is the `lm_head` FP8 copy.

> **Methodology note, because it invalidates naive measurements:** peak memory must be sampled from
> the *training phase only*. A sampler started at process launch measures the load + quantisation
> transient (24.4 GiB for this config) and attributes it to training. Gate the sampler on the
> `post-quantise` log line, as `configs/runs.md` describes.

### 4.3 What dominates the remaining 18.77 GiB

```
weights (FP8 + bf16 embeddings)   13.07 GiB
activations + checkpointing       ~3–5 GiB
LoRA params + AdamW state (fp32)  0.13 GiB
CUDA/HIP context + allocator      ~0.6 GiB
```

Activations are the reason the peak does not fall further: with batch 1 and seq 1024, gradient
checkpointing means only layer boundaries are retained, but the FP8 path also keeps its `x8` per
linear for the backward. At these sizes that is a few GB, not tens.

The practical payoff is headroom: **13 GiB of additional space** is what lets you raise `--max-len`
beyond 1024 (the project truncates ~27 % of samples at 1024; p95 is 976 tokens) or run a larger batch
on the same card. It does *not* by itself make the step faster — see §5.6.

---

## 5. Why it is as fast as bf16

### 5.1 Where a training step's time actually goes

Kernel-level profile of the bf16 run (50 steps, torch.profiler, `--profile-steps`):

| bucket | share | notes |
|---|---:|---|
| GEMM (`aten::mm` + Tensile kernels) | **52.5 %** | rocBLAS/Tensile, ~110 TFLOP/s bf16 |
| fusible elementwise (`mul`, `add`, `copy_`, pointwise) | **26.8 %** | RMSNorm ×6/layer, RoPE, residuals |
| attention fwd+bwd | ~13 % | `_efficient_attention` |
| other (softmax, reductions) | ~8 % | |

FP8 can only accelerate the first bucket. That immediately caps the achievable speedup:
`1 / (0.475 + 0.525/1.72) = 1.23×` even with a free 1.72× GEMM, and less once quantisation is paid for.

### 5.2 The GEMM speedup, per projection (measured on the shipped wheel, M = 1024)

| projection | N × K | bf16 | FP8 | speedup | bf16 TFLOP/s | FP8 TFLOP/s |
|---|---|---:|---:|---:|---:|---:|
| `q_proj` | 4096 × 3840 | 0.273 ms | 0.177 ms | 1.54× | 118.0 | 182.1 |
| `k_proj` | 2048 × 3840 | 0.137 ms | 0.117 ms | 1.17× | 117.7 | 137.7 |
| `v_proj` | 2048 × 3840 | 0.131 ms | 0.115 ms | 1.14× | 123.2 | 140.0 |
| `o_proj` | 3840 × 4096 | 0.341 ms | 0.155 ms | 2.20× | 94.4 | 207.8 |
| `gate_proj` | 15360 × 3840 | 0.945 ms | 0.553 ms | 1.71× | 127.9 | 218.6 |
| `up_proj` | 15360 × 3840 | 1.002 ms | 0.739 ms | 1.36× | 120.6 | 163.5 |
| `down_proj` | 3840 × 15360 | 1.129 ms | 0.712 ms | 1.59× | 107.0 | 169.7 |
| **one layer (7 projs)** | | **3.957 ms** | **2.567 ms** | **1.54×** | | |
| × 48 layers (forward only) | | 190 ms | 123 ms | | | |

Which gives, at a 52.5 % GEMM share, an Amdahl projection of **1.226×** for the step.

Two observations that matter more than the average:

* **The square-GEMM benchmark lies.** A 4096³ FP8 matmul measures **1.96×**; the real shapes give
  1.54×. Small-M skinny GEMMs use the tensor cores less efficiently, and `down_proj`'s K = 15360 is
  the worst case. Any projection built on a square benchmark will overstate FP8 by ~25 %.
* **RowWise is not a cheaper TensorWise.** With per-token activation scales and per-channel weight
  scales, the same shapes run at 1.27× instead of 1.72×, and `down_proj` collapses from 1.86× to
  1.14×. The precision-vs-speed knob in `_scaled_mm` is the *scaling scheme*, not the format.

### 5.3 The quantisation tax, and how it was reduced

The GEMM saving must be paid for by the cast. Per 1024×3840 activation tile, measured:

| quantiser | cost | passes over x |
|---|---:|---|
| fp32 divide → clamp → cast | 0.108 ms | read bf16, write fp32, read fp32, write fp8 ≈ 3 |
| fp32 multiply → cast | 0.066 ms | 2–3 |
| **bf16 multiply by 2⁻ᵏ → cast** | **0.036 ms** | 2 |
| cast only (no scale) | 0.013 ms | 2 |
| per-row `amax` reduction alone | 0.027 ms | 1 |

My first implementation used *per-row dynamic* scaling (amax + fp32 divide + clamp + cast). That did
not merely reduce the win — it inverted it: the seven projections of one layer took **4.78 ms in FP8
versus 3.85 ms in bf16 (0.81×)**, i.e. FP8 was 24 % slower end-to-end. The path from 0.81× to the
shipped configuration was three changes:

1. **group the quantisation** (q/k/v and gate/up share a tensor) — removes 3 of 7 casts per layer;
2. **power-of-two scales** so the multiply is an exact exponent shift and no clamp is needed;
3. **TensorWise kernel** via per-tensor weight scales.

With those, the *forward* of a layer is 1.34× faster than bf16 including quantisation
(`scripts/fp8_layer_bench.py` reports per-variant numbers for exactly this comparison).

### 5.4 Predicted vs achieved

| step | number |
|---|---:|
| GEMM-only speedup, real shapes | 1.54× |
| … applied to a 52.5 % GEMM share | 1.226× |
| forward-only, quantisation included | 1.34× |
| … as a step projection | 1.15× |
| **achieved, shipped wheel (dual-copy)** | **1.080×** |
| **achieved, patched build (dynamic)** | **0.998×** |

The gap between 1.15× and 1.08× is the **backward's** quantisation: every linear also quantises `dy`,
which the forward-only layer benchmark does not see. 328 extra casts per step cost a few percent, and
that is where the projection goes.

### 5.5 The fork caveat — and why "as fast as bf16" has two meanings

The patched build is a from-source v2.14.1. Its bf16 GEMM path is **13.7× slower** than AMD's shipped
wheel:

| | shipped wheel | from-source build |
|---|---:|---:|
| bf16 `gate_proj` 15360×3840 | **1.013 ms** | **13.924 ms** |
| bf16 `down_proj` 3840×15360 | 0.922 ms | 14.691 ms |
| FP8 `gate_proj` | 0.568 ms | **0.527 ms** |

Cause: the wheel **bundles its own tuned BLAS** — `torch/lib/librocblas.so`, `libhipblaslt.so`, and
`rocblas/library/*gfx1201*.dat`, `hipblaslt/library/*gfx1201*` — while a from-source build links the
*system* `/opt/rocm` rocBLAS, whose gfx1201 Tensile set is `..._fallback_gfx1201.dat`, i.e. untuned
fallback kernels. Grafting the wheel's libraries onto the fork fails on ABI skew
(`undefined symbol: rocblas_set_batch_alpha_stride`; the wheel is `+rocm7.2`, the system SDK is 10.1).

Consequences:

* **Against bf16 on the same build**, FP8 is **5.76× faster** (182.8 → 31.71 min for 2,000 steps).
  That comparison is real but flattering: it is mostly *routing around broken bf16 kernels*, not the
  format.
* **Against bf16 on AMD's wheel**, FP8 is **0.998× — parity.** This is the honest, like-for-like
  comparison, and it is the one in the headline table.
* The dual-copy configuration on the wheel reaches **1.080×**, which is the purest measure of what
  FP8 buys on hardware with working kernels for both formats.

Getting the patched build's *own* bf16 to wheel speed is an environment problem (point the build at a
gfx1201-tuned rocBLAS), not a kernel problem, and it was not solved here.

### 5.6 Why the freed memory did not buy speed

The obvious next move — spend the 13 GiB of headroom on a bigger batch — was measured and lost:

| config | 2,000-step-equivalent | peak VRAM |
|---|---:|---:|
| bs 1 × accum 4 | **2.96 min** (200 steps) | 25.0 GB |
| bs 2 × accum 2 (same effective batch) | 3.34 min | 27.3 GB |

**13 % slower.** GPU utilisation during a run is 99–100 % (15 samples over 60 s), so there was no idle
time for a larger batch to reclaim, while activation memory doubled. The headroom is useful for longer
sequences or a larger model, not for throughput at bs 1.

---

## 6. How this maps onto Gemma 4 12B specifically

### 6.1 Architecture, from `config.json`

```
architectures   Gemma4UnifiedForConditionalGeneration   model_type gemma4_unified
dtype           bfloat16
text_config     48 layers, hidden 3840, intermediate 15360
                head_dim 256, global_head_dim 512, attention_k_eq_v true
                final_logit_softcapping 30.0, hidden_activation gelu_pytorch_tanh
                layer_types: sliding_attention (window 1024) interleaved with full_attention,
                             final layer always global
vocab           262144, eos [1, 106]
special tokens  image 258880, audio 258881, boi 255999, boa 256000
```

"Unified" means **encoder-free**: image patches and audio waveforms are projected straight into the
embedding space by linear layers, so the towers are dead weight for a text task (0.10 GiB — left in
place, since they never run).

### 6.2 The 328 quantised linears

| group | count | shape |
|---|---:|---|
| `self_attn.{q,k,v,o}_proj` | **184** | q 4096×3840, k/v 2048×3840, o 3840×4096 |
| `mlp.{gate,up,down}_proj` | **144** | gate/up 15360×3840, down 3840×15360 |
| `lm_head` (separate FP8 copy) | 1 | 262144×3840 |
| `embed_tokens` | 0 | bf16, tied, row gather |

Note 184 rather than 192: `v_proj` exists in only **40** of the 48 layers (`48+48+40+48`). That
asymmetry is real in the checkpoint — a completeness assertion over `v_proj` will fail on this model,
though a name-glob LoRA target still selects all 40 correctly.

Also present per layer: `input_layernorm`, `post_attention_layernorm`, `pre_feedforward_layernorm`,
`post_feedforward_layernorm`, `self_attn.q_norm`, `self_attn.k_norm` — **six RMSNorms per layer, 288
per forward pass**, plus a per-layer `layer_scalar`. That is a large part of the 26.8 % elementwise
bucket, and it is untouched by FP8.

### 6.3 Why per-tensor weight scales are safe *on this model*

Measured relative error of FP8 quantisation on four real Gemma matrices:

| matrix | per-channel | per-tensor | ratio |
|---|---:|---:|---:|
| `layers.0.mlp.down_proj` | 0.0265 | 0.0264 | 1.00× |
| `layers.0.mlp.gate_proj` | 0.0264 | 0.0265 | 1.00× |
| `layers.24.self_attn.q_proj` | 0.0264 | 0.0265 | 1.00× |
| `layers.47.self_attn.o_proj` | 0.0265 | 0.0265 | 1.00× |

Identical. Gemma's weights have no per-channel outlier structure, so the coarse scale costs nothing —
and that is what unlocks the TensorWise kernel. **Do not generalise this**: many models (especially
older LLaMA-family checkpoints) do have per-channel outliers where per-tensor FP8 degrades noticeably.
Re-run this check per model.

### 6.4 Why activation scaling is *not* free of outliers

Gemma has genuine **massive activations**. Tracking the per-tensor maximum over the first 60 steps
gives `amax = 5568` in the forward — so a frozen scale is `2^ceil(log2(5568/448)) = 16`. Typical
activations of magnitude 1–30 then land at 0.06–1.9 in E4M3, which is representable but leaves little
headroom for the *small* values in the same tensor.

This is the root cause of the accuracy difference between frozen (MCC 0.6295) and dynamic
(MCC 0.6767) scaling, and it is why recalibrating after the warmup spike did **not** help: the outliers
are steady-state, not a first-step artefact. The only real fix is finer-grained scaling (per-row),
which forces the RowWise kernel and gives back the speed.

### 6.5 The LM head is not an afterthought

`262144 × 3840 × 1024` per forward, and the same again in the backward — the largest GEMM in the model.
Tying it to the embedding table means it cannot simply be quantised in place, hence the dedicated
copy. On builds with working bf16 kernels the head is ~6 % of the step; on the patched build it was
**20.4 %**. Either way, leaving it in bf16 is a mistake, and that mistake cost 449 → 583 tok/s.

---

## 7. Benchmarks: bf16 vs FP8 dynamic

### 7.1 Training cost

Same data (`train2000.jsonl`, sha1 `896cd477…4209e90`), seed 42, identical recipe, one R9700, nothing
else resident.

| metric | bf16 (wheel) | FP8 dynamic (patched) | delta |
|---|---:|---:|---:|
| wall clock, 2,000 steps | 31.64 min | **31.71 min** | +0.2 % |
| throughput | 569 tok/s | 568 tok/s | −0.2 % |
| peak VRAM (on-card, training phase) | 26.39 GiB | **18.77 GiB** | **−7.62 GiB (−28.9 %)** |
| allocated after quantisation | 23.22 GiB | 13.18 GiB | −10.04 GiB |
| skipped batches | 0 | **0** | — |
| grad-norm mean | 15.65 | 57.15 | — |
| final loss (step 1750) | 0.346 | 0.354 | +0.008 |
| tokens | 1,081,070 | 1,081,070 | identical |

### 7.2 Quality — BenchVul n = 2,099

| metric | bf16 | FP8 dynamic | delta | gate | verdict |
|---|---:|---:|---:|---|---|
| **MCC** | 0.6593 | **0.6767** | **+0.0174** | ≤0.03 | pass |
| **Accuracy** | 0.8290 | **0.8366** | +0.0076 | ≤0.02 | pass |
| **F1** | 0.8231 | **0.8277** | +0.0046 | ≤0.03 | pass |
| **ROC-AUC** | 0.8996 | **0.9079** | +0.0083 | ≤0.02 | pass |
| PR-AUC | 0.9071 | 0.9128 | +0.0057 | — | — |
| Brier | 0.1785 | 0.1865 | +0.0080 | — | — |
| ECE (15 bins) | 0.1997 | 0.2230 | +0.0233 | — | worse |

### 7.3 Subsets — real-world vs synthetic

BenchVul is only 18.1 % real-world (379 of 2,099), so the split is reported separately.

| config | real (n=379) MCC | real AUC | synthetic (n=1,720) MCC | synthetic AUC |
|---|---:|---:|---:|---:|
| bf16 | 0.6469 | 0.8998 | 0.6787 | 0.9091 |
| **FP8 dynamic** | **0.6481** | 0.8971 | **0.6979** | **0.9205** |
| FP8 dual (wheel) | 0.6520 | 0.9009 | 0.6897 | 0.9216 |
| FP8 frozen | 0.6464 | 0.8902 | 0.6495 | 0.9014 |

On the real-world subset FP8 dynamic is indistinguishable from bf16 (0.6481 vs 0.6469). The synthetic
subset is where it gains, and it is also where the frozen variant loses badly — consistent with the
frozen scale being most destructive on the widest activation distributions.

### 7.4 Kernel-time breakdown, bf16 vs FP8 (50 steps, same recipe)

| bucket | bf16 | FP8 (dual, wheel) |
|---|---:|---:|
| GEMM (`aten::mm` + Tensile `Cijk_*BBS*`) | 26.5 s + 18.3 s | 11.3 s + 9.0 s (`_scaled_mm` + `Cijk_*F8BS*`) |
| `aten::mul` (quantiser + RoPE + gating) | 4.42 s | 5.05 s |
| `aten::copy_` (casts) | 2.43 s | 3.08 s |
| extra elementwise (`128,8` unroll) | ~0 | 1.25 s |
| attention fwd + bwd | 11.8 s | 11.8 s |
| norms / add / misc | ~2.9 s | ~2.6 s |

The GEMM bucket roughly halves; the quantiser gives back ~2.5 s of that ~24.5 s saving, and attention
is untouched. That decomposition is the whole story of 1.54× (GEMM) → 1.08× (step).

### 7.5 How to read these deltas

* **n = 2,099 with one seed.** The 95 % interval on MCC at this n for a single run is roughly ±0.015,
  so **+0.0174 is at the edge of resolvable**, not a demonstrated improvement. Do not claim FP8
  improves accuracy; claim it does not degrade it.
* **Calibration genuinely gets worse** (ECE 0.1997 → 0.2230, Brier +0.008). E4M3's 3-bit mantissa is a
  real precision loss on the logit margin; ranking metrics (AUC, PR-AUC) tolerate it better than
  probability calibration. If you need calibrated scores — e.g. thresholding at a fixed FPR — re-fit
  the calibration on validation data rather than assuming bf16's calibration transfers.
* **Grad-norm rises** (15.65 → 57.15). FP8 quantisation noise shows up as larger gradients; clipping
  at 1.0 handled it here, but a higher-lr recipe may need re-tuning.
* **Three seeds** is the honest next step (≈2 h) before publishing any of the quality deltas.

---

## 8. Reproduction

```bash
# 1. build the patched torch  (README §"Build": ~50 min, single arch)
git clone https://github.com/pytorch/pytorch.git && cd pytorch && git checkout v2.14.1
git submodule update --init --recursive --depth 1
git apply .../patches/0001-scaledblas-rowmajor-mat2-rocm.patch
git apply .../patches/0002-loadhip-hipfile-optional.patch
python tools/amd_build/build_amd.py          # generates aten/src/ATen/hip/ -- required
ROCM_HOME=/opt/rocm PYTORCH_ROCM_ARCH=gfx1201 MAX_JOBS=$(nproc) \
  USE_ROCM=1 USE_CUDA=0 USE_DISTRIBUTED=0 BUILD_TEST=0 python setup.py develop

# 2. verify the patch landed (stock build raises here)
python -c "import torch; a=torch.zeros(16,16,device='cuda',dtype=torch.float8_e4m3fn); \
s=torch.ones(1,1,device='cuda'); torch._scaled_mm(a,a,scale_a=s,scale_b=s,out_dtype=torch.bfloat16)"

# 3. validate numerics and memory before training
python scripts/fp8_validate.py --device cuda:0     # fwd/dgrad rel error vs bf16
python scripts/mem_probe.py --steps 3 --fp8        # phase-by-phase memory

# 4. train
python src/train_lora.py --model google/gemma-4-12B-it --train train2000.jsonl --out runs/fp8 \
  --max-len 1024 --max-code-tokens 900 --grad-accum 4 --batch-size 1 \
  --rank 8 --alpha 16 --lr 2e-5 --seed 42 \
  --targets q_proj,k_proj,v_proj,o_proj \
  --fp8 --fp8-fast-accum --fp8-lm-head

# 5. score (Radiance serves base + PEFT adapter; 184 modules, rank 8, alpha 16)
python scripts/radiance_eval.py --prompts benchvul_eval_prompts.jsonl \
  --base http://localhost:8001 --model "gemma:titanvul" --out runs/fp8/eval_full.json
```

Flags:

| flag | effect |
|---|---|
| `--fp8` | W8A8 E4M3 on all frozen trunk linears (LoRA targets + MLP) |
| `--fp8-lm-head` | +0.94 GiB: FP8 copy of the 262k-vocab head (separate from tied `embed_tokens`) |
| `--fp8-single-copy {auto,on,off}` | one weight buffer for both products; `auto` probes the build |
| `--fp8-freeze-after N` | freeze activation scales after N steps (+4.5 % speed, −0.05 MCC) |
| `--fp8-calib-start N` | drop calibration maxima before step N |
| `--fp8-w-scale {tensor,channel}` | TensorWise (1.72×) vs RowWise (1.27×) kernel |
| `--fp8-fast-accum` / `--fp8-no-pow2` | kernel accumulate mode / exact-scale mode |
| `--profile-steps N` | dump top kernels by device time |

---

## 9. Failure modes and honest caveats

**Things that will silently ruin a run**

1. **`PYTORCH_HIP_ALLOC_CONF=expandable_segments:True` returns uninitialised memory** on this torch
   build. Reproducer: allocate a 15360×3840 bf16 tensor, free it, `empty_cache()`, then `randn` — the
   new tensor contains garbage (a `NaN` count of `133217445182461302`, i.e. reading unwritten memory).
   It was enabled in nine files of this project before being found. Leave it off.
2. **A single frozen scale for forward and backward** produces `skipped_batches: 204` and a loss of
   2.45 instead of 0.35, without raising. Watch `skipped_batches` in `summary.json`.
3. **Peak memory sampled from process start** reports the quantisation transient (24.4 GiB for a
   config that peaks at 18.7). Gate the sampler on the `post-quantise` line.
4. **A square-GEMM microbenchmark** overstates the FP8 win by ~25 % (1.96× at 4096³ vs 1.54× at real
   shapes). Project from real shapes.
5. **`float()` on a CUDA scalar in the quantiser** costs a host sync per call, ~600 per step, ~25 % of
   throughput. Accumulate on-device.

**Things that were tried and lost (kept in the repo on purpose)**

| attempt | result |
|---|---|
| hand-written Triton FP8 GEMM (`src/fp8_triton.py`) | best of 8 tile configs **0.89–0.97×** bf16; Tensile FP8 reaches 1.58–1.77× |
| fused Triton quantiser | **1.01×** vs the 3-kernel torch path (memory-bound, not launch-bound) |
| batch 2 × accum 2 at constant effective batch | **13 % slower**; GPU already 99–100 % busy |
| TunableOp auto-tuning pass | **+0.7 %** |
| preloading the wheel's tuned rocBLAS into the fork | ABI mismatch (`rocblas_set_batch_alpha_stride`) |
| `ROCBLAS_TENSILE_LIBPATH` → the wheel's library | no effect (version-skewed Tensile data) |
| RowWise per-row activation scaling | GEMM 1.27× vs 1.72× TensorWise; `down_proj` 1.14× vs 1.86× |

**Scope limits**

* This is a **LoRA** path. The FP8 weight is frozen; adapting to full fine-tuning requires FP8 master
  weights, FP8 or scaled optimiser state, and an FP8 weight-gradient GEMM — none of which is here.
* Single card (no DDP), single seed, batch size 1.
* AMD RDNA4 only. The patch is gated on `USE_ROCM`; on CDNA the same reasoning applies but the kernel
  selection differs and was not tested.
* `embed_tokens` stays bf16 by design: it is a lookup, and an FP8 gather is not a thing.

---

## 10. File map

```
patches/0001-scaledblas-rowmajor-mat2-rocm.patch   the only functional PyTorch change (+6/−1)
patches/0002-loadhip-hipfile-optional.patch         build fix for ROCm 10.1 w/o libhipfile-dev
patches/APPLY.md                                    what each patch does and why
src/fp8_linear.py        W8A8 linears: quantise, autograd Function, PEFT patch, self-test
src/fp8_triton.py        hand-written Triton FP8 GEMM (kept because it LOST)
src/train_lora.py        trainer with --fp8* flags; one code path for bf16 and FP8
src/prompts.py           prompt construction with the answer-span invariant
scripts/fp8_validate.py  fwd/dgrad numerics + per-shape throughput, both scaling modes
scripts/fp8_layer_bench.py  one layer, 7 projections, real activation-sharing pattern
scripts/mem_probe.py     phase-by-phase memory accounting (found the transient bug)
scripts/blas_bench.py    is the installed rocBLAS tuned for this arch, or fallback?
configs/runs.md          the exact command behind every number in this file
results/                 raw eval JSONs, summaries, manifests, summary.csv
RESULTS.md               the write-up with corrections issued after review
SPEEDLOG.md              every measurement in order, including the failures
NOTES.md                 the full narrative: what was tried, what broke, what it cost
```

## Licence and provenance

The patches are against upstream PyTorch (BSD-3-Clause); `src/` and `scripts/` are the author's. No
model weights, datasets or credentials are included. Measurements were taken on one Radeon AI PRO
R9700 between 2026-12-12 and 2026-12-13.
