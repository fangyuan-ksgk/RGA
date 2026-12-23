#!/bin/bash


cd ~/rga_evict; PY=~/venv35/bin/python; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True GA_GSUM=1 P2_CKPT=1 P2_IDXCKPT=1 P2_LAYERWISE=1
S=${1:?scratch dir}; mkdir -p analysis/shap_pilot
run() { $PY -W ignore -m rga2.train phase2 --model Qwen/Qwen3-4B --labels gsm/labelsA_0_6b --onpolicy gsm/traces_4b_apigen --onp_frac 1.0 --max_len 8192 --key_layer 26 --k_mix --kmin 8 --kmax 16 --steps ${N:-100} --init ckpt_idx/study4b/p1_rga.pt --seed 0 --out $S/pilot_$1.pt "${@:2}" > analysis/shap_pilot/$1.log 2>&1 || echo "$1 FAILED"; rm -f $S/pilot_$1.pt; }
# 100-step pilots of --lt shap: same traces and K schedule as analysis/lt_pilot (rga.log there is the reference). KL = the indexer's own top-K.
G="--lt shap"
# last round: lower lr (agy), and --lt_noq (no alpha * Q term)
run m4_lr3e-5 $G --lt_m 4 --lr 3e-5; run m16_lr3e-5 $G --lt_m 16 --lr 3e-5
run m4_lr1e-4_noq $G --lt_m 4 --lr 1e-4 --lt_noq; run m16_lr1e-4_noq $G --lt_m 16 --lr 1e-4 --lt_noq; run m16_lr3e-5_noq $G --lt_m 16 --lr 3e-5 --lt_noq
for f in analysis/lt_pilot/rga.log analysis/shap_pilot/*.log; do echo "== $f"; grep -E "^[0-9]+ K|Error" $f; done
