#!/bin/bash
# 8B: code phase 2 with the user's v3 settings (as chain_code3.sh) + LCB at 16k (as chain_lcb16k.sh, 8B budget A = k16 + kb128).
# Starts after LCB16K_4B_DONE. Begins with a 3-step smoke test of both code paths (rule after the 2026-12-03 dsa_topk crash).
cd ~/rga_evict; PY=~/venv35/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True GA_GSUM=1 P2_IDXCKPT=1 P2_LAYERWISE=1 P2_CKPT=1   # memory only; same math
T() { echo "$1 code3_8b $(date +%s) $(date +%T)" >> gsm/times_4bgsm.log; }
die() { echo "CODE3_8B_FAILED $1" >> gsm/chain.log; exit 1; }
while ! grep -qx LCB16K_4B_DONE gsm/chain.log; do grep -q "^LCB16K_FAILED" gsm/chain.log && exit 1; sleep 60; done
M=8B; m=8b; C=ckpt_idx/study$m; R=protocol/results/study$m; S=gsm/smoke_code3_8b; mkdir -p $S
P2="$PY -W ignore -m rga2.train phase2 --model Qwen/Qwen3-$M --labels gsm/labelsA_0_6b --onpolicy gsm/traces_${m}_taco_v2 --onp_frac 1.0 --max_len 8192 --key_layer 26 --k_mix --kmin 8 --kmax 16"
$P2 --steps 3 --init $C/p1_rga.pt --seed 0 --out $S/r.pt > $S/r.log 2>&1 || die smoke_rga
$P2 --steps 3 --init $C/p1_dsa.pt --dsa --dsa_topk 16 --seed 0 --out $S/d.pt > $S/d.log 2>&1 || die smoke_dsa
p2() { [ -f $C/$1.pt ] && return; $P2 --steps 2000 --init $2 $3 --seed $4 --out $C/$1.pt > $R/$1.log 2>&1 && [ -f $C/$1.pt ] || die ${M}_$1; T ${M}_$1; }
p2 rrc3_s0 $C/p1_rga.pt ""                    0
p2 ddc3_s0 $C/p1_dsa.pt "--dsa --dsa_topk 16" 0
p2 rrc3_s1 $C/p1_rga.pt ""                    1
p2 ddc3_s1 $C/p1_dsa.pt "--dsa --dsa_topk 16" 1
echo CODE3_8B_TRAIN_DONE >> gsm/chain.log
KBIG_LAYERS=$(seq -s, 9 20) KBIG=128 $PY -W ignore eval_sparse.py --model Qwen/Qwen3-$M --batch 16 --maxn 16384 --ctx 16384 --W 64 --items 0-999 --dataset lcb --k 16 \
  --rows full,RRC0=$C/rrc3_s0.pt,DDC0=$C/ddc3_s0.pt,RRC1=$C/rrc3_s1.pt,DDC1=$C/ddc3_s1.pt --out $R/code3_lcb16k_A.jsonl > $R/code3_lcb16k_A.log 2>&1
grep -q "vs full" $R/code3_lcb16k_A.log || die 8B_eval
echo LCB16K_8B_DONE >> gsm/chain.log
