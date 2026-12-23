#!/bin/bash
# 100-step pilots (training traces only, same traces and K schedule in every run) to choose lr and entropy for LookThere M = 16.
# 'rga' = the standard phase-2 target under the same 100-step schedule, for scale (its KL is own-top-K, not sampled).
cd ~/rga_evict; PY=~/venv35/bin/python; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True GA_GSUM=1 P2_CKPT=1 P2_IDXCKPT=1 P2_LAYERWISE=1
S=$1
run() { $PY -W ignore -m rga2.train phase2 --model Qwen/Qwen3-4B --labels gsm/labelsA_0_6b --onpolicy gsm/traces_4b_apigen --onp_frac 1.0 --max_len 8192 --key_layer 26 --k_mix --kmin 8 --kmax 16 --steps 100 --init ckpt_idx/study4b/p1_rga.pt --seed 0 --out $S/pilot_$1.pt "${@:2}" > analysis/lt_pilot/$1.log 2>&1 || echo "$1 FAILED"; rm -f $S/pilot_$1.pt; }
G="--lt grpo --lt_m 16"
( run lr1e-4_ent0 $G --lr 1e-4; run lr3e-5_ent0 $G --lr 3e-5; run rga ) &
( run lr1e-4_ent1e-3 $G --lr 1e-4 --lt_ent 0.001; run lr3e-5_ent1e-3 $G --lr 3e-5 --lt_ent 0.001; run lr1e-5_ent0 $G --lr 1e-5 ) &
wait
for f in analysis/lt_pilot/*.log; do echo "== $f"; grep -E "^[0-9]+ K|Error" $f; done
