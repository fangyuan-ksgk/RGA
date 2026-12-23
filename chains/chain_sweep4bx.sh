#!/bin/bash
# step-5 extension (added 2026-11-20 after RR matched full at the lowest pre-set rung, k32+kb128 = 83 keys, on MATH):
# lower rungs on the same diagonal cells (both seeds), MATH
cd ~/rga_evict; PY=~/venv35/bin/python; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T() { echo "$1 sweep4bx $(date +%s) $(date +%T)" >> gsm/times_4bgsm.log; }
while ! grep -qx SWEEP4B_DONE gsm/chain.log; do sleep 60; done
C=ckpt_idx/study4b; R=protocol/results/study4b; MID=$(seq -s, 9 20)
E="$PY -W ignore eval_sparse.py --model Qwen/Qwen3-4B --items 0-999 --batch 64 --maxn 4096 --ctx 4096 --W 16"
MF=gsm/evalmath4b_L4k_k112.jsonl; ROWS=RR0=$C/rr_s0.pt,DD0=$C/dd_s0.pt,RR1=$C/rr_s1.pt,DD1=$C/dd_s1.pt
ev() { KBIG_LAYERS=$MID KBIG=$4 $E --dataset $2 --k $3 --full_from $5 --rows full,$6 --out $R/$1.jsonl > $R/$1.log 2>&1; T $1_end; }
ev sw_math_k16kb128 mathheld 16 128 $MF $ROWS     # 72.5 keys
ev sw_math_k32kb64  mathheld 32 64  $MF $ROWS     # 60.3 keys
ev sw_math_k16kb64  mathheld 16 64  $MF $ROWS     # 50.3 keys
echo SWEEP4BX_DONE >> gsm/chain.log
