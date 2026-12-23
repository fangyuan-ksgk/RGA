#!/bin/bash
# Steps 4 (stage A1 of option A, user's choice 2026-12-02): phase-2 2x2 on GSM8K traces + step-4 evals, with agy's fixes.
#   Reuses the W=64 phase-1 checkpoints (as step 7 v2). Phase 2: --train_W 16 for every run; RGA phase 2 (rr2_s0, rr2_s1, dr2_s0)
#   adds --target_k 128 --pos_target. Same as chain_study4b/8b.sh otherwise: own GSM8K traces at 4096, 2000 steps, K 8-16, k-mix,
#   onp_frac 1.0; diagonal seeds 0/1, off-diagonal seed 0. Evals at budget A (4B k32+kb256, 8B k16+kb128, kb on layers 9-20), W 16,
#   GSM8K and MATH (held-out), items 0-999, 4096 tokens, full rows reused. New names (*2_*, p2v2_*) so nothing old is reused.
#   4B fully before 8B. Step 5 (A2) is a separate chain after the results are checked.
cd ~/rga_evict; PY=~/venv35/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True GA_GSUM=1 P2_IDXCKPT=1 P2_LAYERWISE=1 P2_CKPT=1   # memory only; same math
T() { echo "$1 p2v2 $(date +%s) $(date +%T)" >> gsm/times_4bgsm.log; }
die() { echo "P2V2_FAILED $1" >> gsm/chain.log; exit 1; }
MID=$(seq -s, 9 20); RGA="--target_k 128 --pos_target"
run() { M=$1; K=$2; KB=$3; GF=$4; MF=$5; m=${M,,}; C=ckpt_idx/study$m; R=protocol/results/study$m
  P2="$PY -W ignore -m rga2.train phase2 --model Qwen/Qwen3-$M --labels gsm/labelsA_0_6b --onpolicy gsm/traces_${m}_L4k --onp_frac 1.0 --max_len 4096 --key_layer 26 --k_mix --kmin 8 --kmax 16 --steps 2000 --train_W 16"
  p2() { [ -f $C/$1.pt ] && return; $P2 --init $2 $3 --seed $4 --out $C/$1.pt > $R/$1.log 2>&1 && [ -f $C/$1.pt ] || die ${M}_$1; T ${M}_$1; }
  p2 rr2_s0 $C/p1_rga.pt "$RGA" 0
  p2 dd2_s0 $C/p1_dsa.pt --dsa  0
  p2 rd2_s0 $C/p1_rga.pt --dsa  0
  p2 dr2_s0 $C/p1_dsa.pt "$RGA" 0
  p2 rr2_s1 $C/p1_rga.pt "$RGA" 1
  p2 dd2_s1 $C/p1_dsa.pt --dsa  1
  ROWS=RR0=$C/rr2_s0.pt,DD0=$C/dd2_s0.pt,RD0=$C/rd2_s0.pt,DR0=$C/dr2_s0.pt,RR1=$C/rr2_s1.pt,DD1=$C/dd2_s1.pt
  ev() { [ -f $R/$1.log ] && grep -q "vs full" $R/$1.log && return
    KBIG_LAYERS=$MID KBIG=$KB $PY -W ignore eval_sparse.py --model Qwen/Qwen3-$M --items 0-999 --batch 64 --maxn 4096 --ctx 4096 --W 16 \
      --dataset $2 --k $K --full_from $3 --rows full,$ROWS --out $R/$1.jsonl > $R/$1.log 2>&1; grep -q "vs full" $R/$1.log || die ${M}_$1; T ${M}_$1; }
  ev p2v2_gsm_A  gsm8k    $GF
  ev p2v2_math_A mathheld $MF; }
run 4B 32 256 gsm/eval4b_L4k_l4_k112.jsonl gsm/evalmath4b_L4k_k112.jsonl
echo P2V2_4B_DONE >> gsm/chain.log
run 8B 16 128 gsm/eval8b_L4k_d2_18.jsonl gsm/evalmath8b_L4k_l8_k112_kb512_9_20.jsonl
echo P2V2_DONE >> gsm/chain.log
