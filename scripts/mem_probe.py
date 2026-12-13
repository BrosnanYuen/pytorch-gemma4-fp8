#!/usr/bin/env python3
"""Where does the memory actually go? Phase-by-phase accounting for bf16 vs FP8.

Reports, at each stage: allocated / reserved / peak, plus parameter bytes by dtype.
Run it under both the stock wheel and the patched fork to separate "FP8 costs memory"
from "the fork build costs memory".

    .venv/bin/python scripts/mem_probe.py --steps 3
    ~/torch-fp8/pytorch/.venv/bin/python scripts/mem_probe.py --steps 3 --fp8
"""
import argparse
import os
import sys

os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import torch

G = 2 ** 30


def snap(tag, out):
    a = torch.cuda.memory_allocated() / G
    r = torch.cuda.memory_reserved() / G
    p = torch.cuda.max_memory_allocated() / G
    out.append((tag, a, r, p))
    print(f"  {tag:34s} allocated {a:6.2f}  reserved {r:6.2f}  peak {p:6.2f} GiB", flush=True)


def param_bytes(model):
    tot = {}
    for _, p in model.named_parameters():
        n = p.numel() * p.element_size()
        k = str(p.dtype).replace("torch.", "")
        tot[k] = tot.get(k, 0) + n
    return {k: v / G for k, v in sorted(tot.items(), key=lambda kv: -kv[1])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/gemma-4-12B-it")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--fp8", action="store_true")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--max-code-tokens", type=int, default=900)
    args = ap.parse_args()

    from train_lora import load_model, load_tokenizer
    from prompts import build_example, read_jsonl, collate
    from peft import LoraConfig, get_peft_model

    dev = torch.device(args.device)
    torch.cuda.reset_peak_memory_stats()
    rows, out = [], []
    print("=== load ===")
    tok = load_tokenizer(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model, arch = load_model(args.model, torch.bfloat16, "none", args.device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    snap("after load (bf16)", out)

    targets = [t.strip() for t in "q_proj,k_proj,v_proj,o_proj".split(",")]
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=args.alpha,
                                             lora_dropout=0.05, bias="none",
                                             task_type="CAUSAL_LM",
                                             target_modules=targets))
    snap("after LoRA wrap", out)

    if args.fp8:
        import fp8_linear as FL
        single = FL.supports_rowmajor_mat2(args.device)
        FL.set_options(fast_accum=True, scale_mode="tensor", w_scale_mode="tensor",
                       pow2=True, single_copy=single)
        print(f"  fp8 single_copy={single}")
        st = FL.enable_fp8_linears(model, free_base=True)
        snap("after fp8 quantise", out)
        import gc
        gc.collect(); torch.cuda.empty_cache()
        snap("after empty_cache", out)

    print("  params by dtype (GiB):", param_bytes(model))

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=2e-5, betas=(0.9, 0.95), weight_decay=0.0)
    snap("after AdamW", out)

    ds = [build_example(tok, r, args.max_len, args.max_code_tokens)
          for r in read_jsonl("data/processed/train2000.jsonl")[:args.steps + 1]]
    print("=== steps ===")
    model.train()
    for i, ex in enumerate(ds[: args.steps]):
        b = collate([ex], pad_token_id=tok.pad_token_id or 0)
        b = {k: v.to(dev) for k, v in b.items()}
        torch.cuda.reset_peak_memory_stats()
        o = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], use_cache=False)
        snap(f"step{i} after forward", out)
        logits = o.logits[:, :-1, :]
        tgt = b["labels"][:, 1:]
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)).float(), tgt.reshape(-1), ignore_index=-100)
        snap(f"step{i} after CE", out)
        loss.backward()
        snap(f"step{i} after backward", out)
        opt.step(); opt.zero_grad(set_to_none=True)
        del o, logits, loss
        snap(f"step{i} after opt.step", out)
    print("=== params after ===")
    print("  ", param_bytes(model))


if __name__ == "__main__":
    main()
