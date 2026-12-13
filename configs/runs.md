# Exact commands behind every result

Common: `--model google/gemma-4-12B-it --train train2000.jsonl --epochs 1 --max-len 1024
--max-code-tokens 900 --grad-accum 4 --batch-size 1 --rank 8 --alpha 16 --lr 2e-5
--targets q_proj,k_proj,v_proj,o_proj --seed 42 --log-every 250`
Data: `train2000.jsonl`, sha1 `896cd477770517ba3056569846b7431154209e90` (2,000 rows).

## 1. bf16 baseline (stock wheel)
```
torch 2.14.1+rocm7.2
python src/train_lora.py --device cuda:0 --out runs/base_bf16_2000_clean
```
→ 31.64 min, 569 tok/s, 0 skipped, peak 26.39 GiB on-card.

## 2. FP8 dual-copy (stock wheel)
```
python src/train_lora.py --device cuda:0 --out runs/fp8_2000_tw --fp8 --fp8-fast-accum
```
→ 29.29 min, 614 tok/s, 1.080x, peak 27.08 GiB (*more* than bf16: 2 bytes/param).

## 3. FP8 single-copy + lm_head, frozen scales (patched build)
```
ROCM build with patch 0001
python src/train_lora.py --device cuda:0 --out runs/fork_fp8_2000b \
  --fp8 --fp8-fast-accum --fp8-lm-head --fp8-freeze-after 60
```
→ 30.27 min, 596 tok/s, 1.045x, peak 18.71 GiB, MCC 0.6295.

## 4. FP8 single-copy + lm_head, dynamic scales (patched build)  ← best metrics
```
python src/train_lora.py --device cuda:0 --out runs/fork_fp8_dyn2000 \
  --fp8 --fp8-fast-accum --fp8-lm-head
```
→ 31.71 min, 566 tok/s, 0.998x, peak 18.77 GiB, MCC 0.6767 / Acc 0.8366 / F1 0.8277 / AUC 0.9079.

## Evaluation (all four, identical prompts + scorer)
```
# serve base + adapter through Radiance
radiance --config <yaml with lora: titanvul=<run dir>>
python scripts/radiance_eval.py \
  --prompts benchvul_eval_prompts.jsonl \
  --base http://localhost:8001 --model "<name>:titanvul" \
  --out <run>/eval_full.json --concurrency 8
```
n=2,099, ~348 s per config.

## Memory methodology
`rocm-smi --showmeminfo vram` sampled every 2 s, **gated so sampling starts after the
`post-quantise` log line** — otherwise the peak includes the bf16→fp8 quantisation transient
(which is what made the fork look like it used 25.6 GiB when training needs 18.7).
`scripts/mem_probe.py` gives the phase-by-phase accounting.
