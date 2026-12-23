#!/bin/bash
# Step 7 v3 training (user 2026-12-03): code phase 2 with the user's settings: train window = trace W 64 (no --train_W), RGA target
# top-16 (no --target_k), no --pos_target; DSA target top-16 attention mass (--dsa_topk 16). Same fixed 8k TACO traces as v2
# (gsm/traces_{m}_taco_v2), 2000 steps, K 8-16, k-mix, seeds 0/1, from the same phase-1 checkpoints. Evaluation (LCB at 16k) is a
# separate chain, so the APIGen indexer-error measurement can run in between. 4B only for now.
cd ~/rga_evict; PY=~/venv35/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True GA_GSUM=1 P2_IDXCKPT=1 P2_LAYERWISE=1 P2_CKPT=1   # memory only; same math
T() { echo "$1 code3 $(date +%s) $(date +%T)" >> gsm/times_4bgsm.log; }
die() { echo "CODE3_FAILED $1" >> gsm/chain.log; exit 1; }
M=4B; m=4b; C=ckpt_idx/study$m; R=protocol/results/study$m
P2="$PY -W ignore -m rga2.train phase2 --model Qwen/Qwen3-$M --labels gsm/labelsA_0_6b --onpolicy gsm/traces_${m}_taco_v2 --onp_frac 1.0 --max_len 8192 --key_layer 26 --k_mix --kmin 8 --kmax 16 --steps 2000"
p2() { [ -f $C/$1.pt ] && return; $P2 --init $2 $3 --seed $4 --out $C/$1.pt > $R/$1.log 2>&1 && [ -f $C/$1.pt ] || die ${M}_$1; T ${M}_$1; }
p2 rrc3_s0 $C/p1_rga.pt ""                 0
p2 ddc3_s0 $C/p1_dsa.pt "--dsa --dsa_topk 16" 0
p2 rrc3_s1 $C/p1_rga.pt ""                 1
p2 ddc3_s1 $C/p1_dsa.pt "--dsa --dsa_topk 16" 1
echo CODE3_4B_TRAIN_DONE >> gsm/chain.log
