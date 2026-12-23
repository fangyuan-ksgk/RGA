#!/bin/bash
# LookThere-style phase 2 on 4B APIGen (user 2026-12-22: "try them, LookThere is a good pick"). Code: rga2/lookthere.py.
# Same data, init, steps, K range, seed as rra3_s0 / dda3_s0 (chain_apigen.sh).
# 1) from p1_rga: grpo (LTG) and judge (LTJ), 2000 steps, seed 0.   2) held-out KL on the 100 test traces, vs RRA and DDA.
# 3) from the finished rra3_s0, 2000 MORE steps, seed 1 (other trace order): grpo (RLG) and, as the equal-steps control, the
#    standard RGA target (RRR).   4) held-out KL again with all.
cd ~/rga_evict; PY=~/venv35/bin/python; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True GA_GSUM=1 P2_CKPT=1
C=ckpt_idx/study4b; R=protocol/results/study4b; D=analysis/apigen4b
die() { echo "LT_FAILED $1" >> gsm/chain.log; exit 1; }
T() { echo "$1 apigen $(date +%s) $(date +%T)" >> gsm/times_4bgsm.log; }
P2="$PY -W ignore -m rga2.train phase2 --model Qwen/Qwen3-4B --labels gsm/labelsA_0_6b --onpolicy gsm/traces_4b_apigen --onp_frac 1.0 --max_len 8192 --key_layer 26 --k_mix --kmin 8 --kmax 16 --steps 2000"
tr() { [ -f $C/$1.pt ] || { P2_IDXCKPT=1 P2_LAYERWISE=1 $P2 --out $C/$1.pt "${@:2}" > $R/$1.log 2>&1 || die $1; T 4B_$1; }; }
ev() { $PY -W ignore analysis/indexer_error.py --model Qwen/Qwen3-4B --traces $D/traces --rga_labels $D/labels --dataset apigen --max_len 8192 --ks 16,32,64 \
  --ckpts $2 --out analysis/lt_$1.jsonl > analysis/lt_$1.log 2>&1 || die ev_$1; $PY analysis/indexer_error_summary.py analysis/lt_$1.jsonl > analysis/lt_$1.txt || die sum_$1; T 4B_lt_$1; echo "LT_$1_DONE" >> gsm/chain.log; }
B="RRA=$C/rra3_s0.pt,DDA=$C/dda3_s0.pt,LTG=$C/ltg_s0.pt,LTJ=$C/ltj_s0.pt"
tr ltg_s0 --lt grpo --init $C/p1_rga.pt --seed 0
tr ltj_s0 --lt judge --init $C/p1_rga.pt --seed 0
ev stage1 $B
tr rlg_s0 --lt grpo --init $C/rra3_s0.pt --seed 1
tr rrr_s0 --init $C/rra3_s0.pt --seed 1
ev stage2 "$B,RLG=$C/rlg_s0.pt,RRR=$C/rrr_s0.pt"
