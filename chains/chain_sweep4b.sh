#!/bin/bash
# plan step 5 (4B), fixed before results: diagonal cells (RR/DD, seeds 0 and 1) on the remaining ladder budgets + uniform k112;
# Quest (page 4) and window at the headline per-layer budget A on MATH and GSM8K
cd ~/rga_evict; PY=~/venv35/bin/python; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T() { echo "$1 sweep4b $(date +%s) $(date +%T)" >> gsm/times_4bgsm.log; }
while ! grep -qx QUESTP4_DONE gsm/chain.log; do sleep 60; done
C=ckpt_idx/study4b; R=protocol/results/study4b; MID=$(seq -s, 9 20)
E="$PY -W ignore eval_sparse.py --model Qwen/Qwen3-4B --items 0-999 --batch 64 --maxn 4096 --ctx 4096 --W 16"
GF=gsm/eval4b_L4k_l4_k112.jsonl; MF=gsm/evalmath4b_L4k_k112.jsonl
ROWS=RR0=$C/rr_s0.pt,DD0=$C/dd_s0.pt,RR1=$C/rr_s1.pt,DD1=$C/dd_s1.pt
ev() { KBIG_LAYERS=$MID KBIG=$4 $E --dataset $2 --k $3 --full_from $5 --rows full,$6 --out $R/$1.jsonl > $R/$1.log 2>&1; T $1_end; }
evu() { $E --dataset $2 --k $3 --full_from $4 --rows full,$5 --out $R/$1.jsonl > $R/$1.log 2>&1; T $1_end; }
ev  sw_math_k32kb192 mathheld 32 192 $MF $ROWS
ev  sw_math_k56kb128 mathheld 56 128 $MF $ROWS
ev  sw_math_k32kb128 mathheld 32 128 $MF $ROWS
evu sw_math_k112     mathheld 112    $MF $ROWS
evu sw_gsm_k112      gsm8k    112    $GF $ROWS
ev  sw_gsm_k56kb128  gsm8k    56 128 $GF $ROWS
for B in quest window; do
  SEL_BASELINE=$B QUEST_PAGE=4 KBIG_LAYERS=$MID KBIG=256 $E --dataset mathheld --k 32 --full_from $MF --rows full,${B}p4=$C/rr_s0.pt --out $R/base_math_A_$B.jsonl > $R/base_math_A_$B.log 2>&1; T base_math_$B
  SEL_BASELINE=$B QUEST_PAGE=4 KBIG_LAYERS=$MID KBIG=256 $E --dataset gsm8k    --k 32 --full_from $GF --rows full,${B}p4=$C/rr_s0.pt --out $R/base_gsm_A_$B.jsonl  > $R/base_gsm_A_$B.log 2>&1;  T base_gsm_$B
done
echo SWEEP4B_DONE >> gsm/chain.log
