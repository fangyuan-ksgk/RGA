# rga2 — clean two-phase indexer training + DSA-style sparse decoding

| file | what | replaces |
|---|---|---|
| `model.py` | frozen Qwen3 split into per-layer pieces (qkv / post / head) | `rga35.EvictLM35` (Qwen3 part) |
| `indexer.py` | DSA-form indexer, only the configuration actually used (lagged deep query + current-state query, deep key + optional `k_mix` key branch); loads old checkpoints | `indexer.py` |
| `sparse.py` | masks, gated attention with gate-gradient buffers, teacher-forced sparse forward, KL | duplicated code in `rga_pq.py` / `train_indexer_seg.py` |
| `labels.py` | label A (offline RGA, shared mask, recursive rounds); label B (layer-sequential, per layer) | `rga_pq.py`, `train_indexer_seg.py --lsl_out` |
| `train.py` | `label-rga`, `phase1`, `label-lsl`, `phase2`, `eval` | `train_indexer.py`, `train_indexer_seg.py` (train / eval paths) |
| `decode.py` | batched greedy decoding, indexer key cache + top-k + page-size-1 sparse attention, CUDA graph | `sparse_decode.py` |
| `run_eval.py` | batched MATH500 / GSM8K accuracy, full vs sparse on the same problems | `sparse_decode.py` driver |

Dropped (all were experiments that did not help, results kept in the PDF): online-RGA targets (`--rec`), best-of-N,
prev-selection feedback, doubt/tail loss weights, block selection, label averaging/bias, segment (non-per-layer) masks.

## Recipes actually used

* 0.6B (`s26big_kmix_L`): label A → phase 1, two sizes (4×64 and 32×128). Label B1 from label A (`--start rga`) →
  phase 2 of the small indexer with anchor B1 (800 steps, `s26_lsl`) → label B2 started from that small indexer's own
  picks (`--start indexer`, "DAgger") → phase 2 of the 32×128 indexer with `--k_mix`, anchor B2, 3000 steps.
* 4B / 8B (`s*_kmix_XL`): label A → phase 1 (4×64, 6000 steps) → phase 2 with `--k_mix`, anchor A, 8000 steps.
* Labels and training use the first 2048 tokens of each trace (`--max_len`); budget K ~ LogUniform(16, 128).

## Checks done

* `eval` with the old 0.6B checkpoint reproduces the old KL exactly on a held-out trace (0.0651 / 0.0298 / 0.0168 / 0.0045 at k = 16/32/64/128).
* `label-rga` on the same trace gives the same per-round KL curve up to bf16 noise (1.283, 0.200, 0.066 … 0.006 vs old … 0.005).
* `decode.py` fed the old run's tokens: next-token agreement with `sparse_decode.py` 98–99.7 % (full and sparse).

## Bug found while porting

`sparse_decode.py` gave layers *after* the key layer (0.6B: 21–27, 4B/8B: 27–35) the current token's deep state as
the indexer query, while training always used the previous token's. `decode.py` matches training; `lag_all=False`
reproduces the old behaviour. `run_eval.py --rows full,sparse,sparse_oldlag` measures the effect.

## DSA mapping

| DSA (V3.2) on Hopper/Blackwell | here (A100, `Decoder(fast=True)` → `_step_fast`) |
|---|---|
| indexer K cache, fp8 + scale, page 64 | `Decoder.IK` [layers, B, T, d], bf16 |
| `deep_gemm.fp8_mqa_logits`: Σ_h w·ReLU(q·k) | `kernels.indexer_select`: logits + candidate mask + top-k stage 1 in one Triton kernel, stage 2 writes the attention index list (sink, window, top-k; -1 = skip). Selection = exact fp32 top-k |
| top-k per query, −1 padded | (fused above) |
| FlashMLA sparse (MLA) / FA3 page size 1 (GQA) | `kernels.sparse_attn_decode`: reads the selected cache rows directly |
| dense decoding attention (FA) | `kernels.dense_attn_decode`: split-K with per-row length |
| fused norms / RoPE / cache write | `FrozenLM.fuse()` (fused q/k/v and gate/up weights; torch.compile'd `_qk`, `_tail`, `_add_rms`, `_silu_mul`), `kernels.kv_write` |

Speed (Qwen3-4B, same caliber as vLLM: generate 129 tokens, ignore EOS, (t129 - t1)/128): `bench/bench_ours_e2e.py`
vs `bench/bench_vllm.py`; logs `bench/ours_4b_e2e.log`, `bench/vllm_4b*.log`. Sparse k=8 is at least as fast as vLLM in
every tested config (1.07x at B1/1k up to 3.6x at B64/4k). torch.compile changes ~0.7% of teacher-forced top-1 tokens
vs the uncompiled path (`bench/ab_tf.py`), same order as swapping attention kernels.
