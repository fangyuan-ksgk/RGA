#!/bin/bash
# Step 5 v3 (user's v3 settings): min-key sweep at W 64 (train window = eval window) on the v3 diagonal checkpoints
# (RGA: v1 rr_s0/rr_s1 = W 64, top-16 target; DSA: dd3_s0/dd3_s1 = W 64, top-16 attention-mass target). Starts after V3_DONE.
# Keys/layer = 1 sink + 64 window + selected (k on 22 layers, kb on layers 9-20). Fixed list decided before results; extends the
# v1/v2 ladder downward because the window alone is now 64 keys. Window baseline at budget A re-run with the decode.py fix.
# Quest not re-run here (its W=16 runs are not window-matched; add later if wanted). 4B fully before 8B. die() on failure.
cd ~/rga_evict; PY=~/venv35/bin/python; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T() { echo "$1 sweepv3 $(date +%s) $(date +%T)" >> gsm/times_4bgsm.log; }
die() { echo "SWEEPV3_FAILED $1" >> gsm/chain.log; exit 1; }
while ! grep -qx V3_DONE gsm/chain.log; do grep -q "^V3_FAILED" gsm/chain.log && exit 1; sleep 60; done
MID=$(seq -s, 9 20)
setm() { M=$1; m=${M,,}; C=ckpt_idx/study$m; R=protocol/results/study$m
  E="$PY -W ignore eval_sparse.py --model Qwen/Qwen3-$M --items 0-999 --batch 64 --maxn 4096 --ctx 4096 --W 64"
  DIAG=RR0=$C/rr_s0.pt,DD0=$C/dd3_s0.pt,RR1=$C/rr_s1.pt,DD1=$C/dd3_s1.pt
  if [ $M = 8B ]; then GF=gsm/eval8b_L4k_d2_18.jsonl; MF=gsm/evalmath8b_L4k_l8_k112_kb512_9_20.jsonl
  else GF=gsm/eval4b_L4k_l4_k112.jsonl; MF=gsm/evalmath4b_L4k_k112.jsonl; fi; }
done_() { [ -f $R/$1.log ] && grep -q "vs full" $R/$1.log; }
fin() { grep -q "vs full" $R/$1.log || die ${M}_$1; T ${M}_$1; }
ev()  { done_ $1 && return; KBIG_LAYERS=$MID KBIG=$4 $E --dataset $2 --k $3 --full_from $5 --rows full,$DIAG --out $R/$1.jsonl > $R/$1.log 2>&1; fin $1; }
evu() { done_ $1 && return; $E --dataset $2 --k $3 --full_from $4 --rows full,$DIAG --out $R/$1.jsonl > $R/$1.log 2>&1; fin $1; }
win() { done_ $1 && return; SEL_BASELINE=window KBIG_LAYERS=$MID KBIG=$4 $E --dataset $2 --k $3 --full_from $5 --rows full,window=$C/rr_s0.pt --out $R/$1.jsonl > $R/$1.log 2>&1; fin $1; }
# ---- 4B (keys/layer in comments)
setm 4B
ev  sw3_math_k32kb128 mathheld 32 128 $MF     # 131
ev  sw3_math_k16kb128 mathheld 16 128 $MF     # 121
ev  sw3_math_k16kb64  mathheld 16 64  $MF     # 98
ev  sw3_math_k16kb32  mathheld 16 32  $MF     # 87
ev  sw3_math_k8kb32   mathheld 8  32  $MF     # 82
ev  sw3_math_k8kb16   mathheld 8  16  $MF     # 76
evu sw3_math_k4       mathheld 4          $MF # 69
ev  sw3_gsm_k16kb64   gsm8k    16 64  $GF     # 98
ev  sw3_gsm_k8kb16    gsm8k    8  16  $GF     # 76
win base3_math_A_window mathheld 32 256 $MF   # 176, window only
win base3_gsm_A_window  gsm8k    32 256 $GF
echo SWEEPV3_4B_DONE >> gsm/chain.log
# ---- 8B (budget A = k16+kb128 = 120.5 keys at W 64)
setm 8B
ev  sw3_math_k32kb192 mathheld 32 192 $MF     # 153 (agy: upper bracket in case 8B fails at A)
evu sw3_math_k112     mathheld 112        $MF # 177
ev  sw3_math_k16kb64  mathheld 16 64  $MF     # 98
ev  sw3_math_k16kb32  mathheld 16 32  $MF     # 87
ev  sw3_math_k8kb32   mathheld 8  32  $MF     # 82
ev  sw3_math_k8kb16   mathheld 8  16  $MF     # 76
evu sw3_math_k4       mathheld 4          $MF # 69
ev  sw3_gsm_k16kb64   gsm8k    16 64  $GF     # 98
ev  sw3_gsm_k8kb16    gsm8k    8  16  $GF     # 76
win base3_math_A_window mathheld 16 128 $MF   # 120.5, window only
win base3_gsm_A_window  gsm8k    16 128 $GF
echo SWEEPV3_DONE >> gsm/chain.log
