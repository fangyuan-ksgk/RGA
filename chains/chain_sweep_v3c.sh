#!/bin/bash
# Addendum (2026-12-07, agy's suggestion): 4B MATH rung at 153 keys/layer (k32+kb192, W 64) between budget A (176, both arms match) and
# 131 (both fail on seed 0), to resolve the 4B MATH min-key headline. Same settings as chain_sweep_v3.sh. After SWEEPV3B_DONE.
cd ~/rga_evict; PY=~/venv35/bin/python; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
die() { echo "SWEEPV3C_FAILED $1" >> gsm/chain.log; exit 1; }
while ! grep -qx SWEEPV3B_DONE gsm/chain.log; do grep -qE "^SWEEPV3B?_FAILED" gsm/chain.log && exit 1; sleep 60; done
C=ckpt_idx/study4b; R=protocol/results/study4b
KBIG_LAYERS=$(seq -s, 9 20) KBIG=192 $PY -W ignore eval_sparse.py --model Qwen/Qwen3-4B --items 0-999 --batch 64 --maxn 4096 --ctx 4096 --W 64 --dataset mathheld --k 32 \
  --full_from gsm/evalmath4b_L4k_k112.jsonl --rows full,RR0=$C/rr_s0.pt,DD0=$C/dd3_s0.pt,RR1=$C/rr_s1.pt,DD1=$C/dd3_s1.pt --out $R/sw3_math_k32kb192.jsonl > $R/sw3_math_k32kb192.log 2>&1
grep -q "vs full" $R/sw3_math_k32kb192.log || die 4B_k32kb192
echo SWEEPV3C_DONE >> gsm/chain.log
