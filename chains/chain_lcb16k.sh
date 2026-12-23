#!/bin/bash
# LCB at 16k (user 2026-12-03: "report evaluation accuracy at 16k context budget (we measure accuracy upon completion), record the
# behavior"). 4B, v3 code checkpoints (rrc3/ddc3, seeds 0/1, chain_code3.sh), W 64 (= training window), budget A (k32 + kb256 on
# layers 9-20), LCB items 0-999, maxn = ctx = 16384, batch 16 (agy: 32 OOMs at 16k). Full attention re-run at 16k in the same job.
# Starts after CODE3_4B_TRAIN_DONE. Behaviour (finish rate, lengths, loops, accuracy by cap) analysed afterwards with
# analysis/cap_curve.py and analysis/loop_period.py.
cd ~/rga_evict; PY=~/venv35/bin/python; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
die() { echo "LCB16K_FAILED $1" >> gsm/chain.log; exit 1; }
while ! grep -qx CODE3_4B_TRAIN_DONE gsm/chain.log; do grep -q "^CODE3_FAILED" gsm/chain.log && exit 1; sleep 60; done
C=ckpt_idx/study4b; R=protocol/results/study4b
KBIG_LAYERS=$(seq -s, 9 20) KBIG=256 $PY -W ignore eval_sparse.py --model Qwen/Qwen3-4B --batch 16 --maxn 16384 --ctx 16384 --W 64 --items 0-999 --dataset lcb --k 32 \
  --rows full,RRC0=$C/rrc3_s0.pt,DDC0=$C/ddc3_s0.pt,RRC1=$C/rrc3_s1.pt,DDC1=$C/ddc3_s1.pt --out $R/code3_lcb16k_A.jsonl > $R/code3_lcb16k_A.log 2>&1
grep -q "vs full" $R/code3_lcb16k_A.log || die 4B_eval
echo LCB16K_4B_DONE >> gsm/chain.log
