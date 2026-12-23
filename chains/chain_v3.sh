#!/bin/bash
# Step 4 v3 (user decisions 2026-12-03): train window stays 64 and EVALUATION is aligned to it (--W 64); RGA phase-2 target stays
# top-16 (no --target_k); NO --pos_target; DSA phase-2 target limited to the top-16 attention-mass keys (--dsa_topk 16).
# RGA phase 2 is then exactly v1 (rr_s0, rr_s1, dr_s0 reused, trained at W=64, top-16 target, no pos filter). Only DSA phase 2 is
# retrained: dd3_s0, rd3_s0, dd3_s1 (as v1 dd/rd otherwise: same init, traces, 2000 steps, K 8-16, k-mix, seeds).
# Eval: budget A (4B k32+kb256, 8B k16+kb128, layers 9-20), W 64, GSM8K and MATH 0-999 at 4096, full rows reused. 4B then 8B.
# Keys/layer now = 1 sink + 64 window + selected: 4B A = 176.1, 8B A = 120.5.
cd ~/rga_evict; PY=~/venv35/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True GA_GSUM=1 P2_IDXCKPT=1 P2_LAYERWISE=1 P2_CKPT=1   # memory only; same math
T() { echo "$1 v3 $(date +%s) $(date +%T)" >> gsm/times_4bgsm.log; }
die() { echo "V3_FAILED $1" >> gsm/chain.log; exit 1; }
while ! grep -qx LCB16K_8B_DONE gsm/chain.log; do grep -q "^CODE3_8B_FAILED" gsm/chain.log && exit 1; sleep 60; done   # queued after the 8B 16k LCB eval (2026-12-05)
MID=$(seq -s, 9 20)
run() { M=$1; K=$2; KB=$3; GF=$4; MF=$5; m=${M,,}; C=ckpt_idx/study$m; R=protocol/results/study$m
  P2="$PY -W ignore -m rga2.train phase2 --model Qwen/Qwen3-$M --labels gsm/labelsA_0_6b --onpolicy gsm/traces_${m}_L4k --onp_frac 1.0 --max_len 4096 --key_layer 26 --k_mix --kmin 8 --kmax 16 --steps 2000 --dsa --dsa_topk 16"
  p2() { [ -f $C/$1.pt ] && return; $P2 --init $2 --seed $3 --out $C/$1.pt > $R/$1.log 2>&1 && [ -f $C/$1.pt ] || die ${M}_$1; T ${M}_$1; }
  p2 dd3_s0 $C/p1_dsa.pt 0
  p2 rd3_s0 $C/p1_rga.pt 0
  p2 dd3_s1 $C/p1_dsa.pt 1
  ROWS=RR0=$C/rr_s0.pt,DD0=$C/dd3_s0.pt,RD0=$C/rd3_s0.pt,DR0=$C/dr_s0.pt,RR1=$C/rr_s1.pt,DD1=$C/dd3_s1.pt
  ev() { [ -f $R/$1.log ] && grep -q "vs full" $R/$1.log && return
    KBIG_LAYERS=$MID KBIG=$KB $PY -W ignore eval_sparse.py --model Qwen/Qwen3-$M --items 0-999 --batch 64 --maxn 4096 --ctx 4096 --W 64 \
      --dataset $2 --k $K --full_from $3 --rows full,$ROWS --out $R/$1.jsonl > $R/$1.log 2>&1; grep -q "vs full" $R/$1.log || die ${M}_$1; T ${M}_$1; }
  ev p2v3_gsm_A  gsm8k    $GF
  ev p2v3_math_A mathheld $MF; }
run 4B 32 256 gsm/eval4b_L4k_l4_k112.jsonl gsm/evalmath4b_L4k_k112.jsonl
echo V3_4B_DONE >> gsm/chain.log
run 8B 16 128 gsm/eval8b_L4k_d2_18.jsonl gsm/evalmath8b_L4k_l8_k112_kb512_9_20.jsonl
echo V3_DONE >> gsm/chain.log
