#!/bin/bash
# LookThere retrain after analysis/lt_gradcheck (code right, M = 4 too noisy, lr 3e-4 too high): M = 16, no entropy bonus, two
# learning rates 1e-4 / 3e-4 (100-step pilots on training traces, analysis/lt_pilot/: the bonus hurt, KL fell faster with higher lr
# up to the highest piloted, 1e-4). Both run at the same time. All else as ltg_s0 / rra3_s0 (init p1_rga, 2000 steps, K 8-16, seed 0). The lr is chosen on the
# TRAINING log (mean KL/tok over the last logged avg25 values), not on the test traces; both are reported.
cd ~/rga_evict; PY=~/venv35/bin/python; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True GA_GSUM=1 P2_CKPT=1
C=ckpt_idx/study4b; R=protocol/results/study4b; D=analysis/apigen4b
die() { echo "LT2_FAILED $1" >> gsm/chain.log; exit 1; }
P2="$PY -W ignore -m rga2.train phase2 --model Qwen/Qwen3-4B --labels gsm/labelsA_0_6b --onpolicy gsm/traces_4b_apigen --onp_frac 1.0 --max_len 8192 --key_layer 26 --k_mix --kmin 8 --kmax 16 --steps 2000 --init $C/p1_rga.pt --seed 0 --lt grpo --lt_m 16"
for v in "a 1e-4" "b 3e-4"; do set -- $v; n=ltg16${1}_s0; (
  [ -f $C/$n.pt ] || { P2_IDXCKPT=1 P2_LAYERWISE=1 $P2 --lr $2 --out $C/$n.pt > $R/$n.log 2>&1 || die $n; echo "4B_$n apigen $(date +%s) $(date +%T)" >> gsm/times_4bgsm.log; } ) &
done; wait
[ -f $C/ltg16a_s0.pt ] && [ -f $C/ltg16b_s0.pt ] || die train
$PY -W ignore analysis/indexer_error.py --model Qwen/Qwen3-4B --traces $D/traces --rga_labels $D/labels --dataset apigen --max_len 8192 --ks 16,32,64 \
  --ckpts RRA=$C/rra3_s0.pt,DDA=$C/dda3_s0.pt,LG16a=$C/ltg16a_s0.pt,LG16b=$C/ltg16b_s0.pt --out analysis/lt_stage1b.jsonl > analysis/lt_stage1b.log 2>&1 || die ev
$PY analysis/indexer_error_summary.py analysis/lt_stage1b.jsonl > analysis/lt_stage1b.txt || die sum
$PY analysis/lt_sign.py analysis/lt_stage1b.jsonl RRA,DDA > analysis/lt_stage1b_sign.txt || die sign
echo LT2_DONE >> gsm/chain.log
