#!/bin/bash
# plan steps 3-4 (4B), settings fixed before results:
#   phase 1: 6000 steps, AdamW lr 1e-3 OneCycle, 4 heads d 64, seed 0, --stream, same 5000 train traces; RGA arm vs DSA arm
#   phase-1 eval: each P1 checkpoint copied to all layers; GSM8K @A, MATH @A, MATH @B   (A = k32+kb256, B = k56+kb128, layers 9-20)
#   phase 2: 2x2 from each P1 checkpoint, own GSM8K traces (gsm/traces_4b_L4k), 2000 steps, K 8-16, --k_mix, onp_frac 1.0;
#            diagonal cells seeds 0 and 1, off-diagonal seed 0
#   phase-2 eval: GSM8K @A and MATH @A; min-k sweep on the diagonal comes later
cd ~/rga_evict; PY=~/venv35/bin/python; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T() { echo "$1 study4b $(date +%s) $(date +%T)" >> gsm/times_4bgsm.log; }
while ! grep -qx P1LABEL4B_DONE gsm/chain.log; do sleep 60; done
D=protocol/data; C=ckpt_idx/study4b; R=protocol/results/study4b; mkdir -p $C $R
P1="$PY -W ignore -m rga2.train phase1 --model Qwen/Qwen3-4B --labels $D/p1_labels_4b/train --attn_labels $D/p1_attn_4b/train --key_layer 26 --heads 4 --d 64 --steps 6000 --seed 0 --stream"
[ -f $C/p1_rga.pt ] || $P1 --out $C/p1_rga.pt > $R/p1_rga.log 2>&1; T p1_rga_end
[ -f $C/p1_dsa.pt ] || $P1 --dsa --out $C/p1_dsa.pt > $R/p1_dsa.log 2>&1; T p1_dsa_end
echo STUDY4B_P1_DONE >> gsm/chain.log
MID=$(seq -s, 9 20); E="$PY -W ignore eval_sparse.py --model Qwen/Qwen3-4B --items 0-999 --batch 64 --maxn 4096 --ctx 4096 --W 16"
GF=gsm/eval4b_L4k_l4_k112.jsonl; MF=gsm/evalmath4b_L4k_k112.jsonl
ev() { # tag dataset k kb fullfrom rows
  KBIG_LAYERS=$MID KBIG=$4 $E --dataset $2 --k $3 --full_from $5 --rows full,$6 --out $R/$1.jsonl > $R/$1.log 2>&1; T $1_end; }
ev p1_gsm_A  gsm8k    32 256 $GF P1R=$C/p1_rga.pt,P1D=$C/p1_dsa.pt
ev p1_math_A mathheld 32 256 $MF P1R=$C/p1_rga.pt,P1D=$C/p1_dsa.pt
ev p1_math_B mathheld 56 128 $MF P1R=$C/p1_rga.pt,P1D=$C/p1_dsa.pt
echo STUDY4B_P1EVAL_DONE >> gsm/chain.log
P2="$PY -W ignore -m rga2.train phase2 --model Qwen/Qwen3-4B --labels gsm/labelsA_0_6b --onpolicy gsm/traces_4b_L4k --onp_frac 1.0 --max_len 4096 --key_layer 26 --k_mix --kmin 8 --kmax 16 --steps 2000"
p2() { # name init extra seed
  [ -f $C/$1.pt ] || { $P2 --init $2 $3 --seed $4 --out $C/$1.pt > $R/$1.log 2>&1 || P2_CKPT=1 $P2 --init $2 $3 --seed $4 --out $C/$1.pt > $R/$1_ckpt.log 2>&1; }; T $1_end; }
p2 rr_s0 $C/p1_rga.pt ""    0
p2 dd_s0 $C/p1_dsa.pt --dsa 0
p2 rd_s0 $C/p1_rga.pt --dsa 0
p2 dr_s0 $C/p1_dsa.pt ""    0
p2 rr_s1 $C/p1_rga.pt ""    1
p2 dd_s1 $C/p1_dsa.pt --dsa 1
echo STUDY4B_P2_DONE >> gsm/chain.log
ROWS=RR0=$C/rr_s0.pt,DD0=$C/dd_s0.pt,RD0=$C/rd_s0.pt,DR0=$C/dr_s0.pt,RR1=$C/rr_s1.pt,DD1=$C/dd_s1.pt
ev p2_gsm_A  gsm8k    32 256 $GF $ROWS
ev p2_math_A mathheld 32 256 $MF $ROWS
echo STUDY4B_DONE >> gsm/chain.log
