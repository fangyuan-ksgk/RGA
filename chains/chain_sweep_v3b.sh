#!/bin/bash
# Addendum to chain_sweep_v3.sh (2026-12-07): 8B DSA failed the both-seeds rule at budget A (120.5 keys) on GSM8K too, so add the same
# upper rungs as for MATH (k32+kb192 = 153, uniform k112 = 177) on GSM8K. Same settings/functions as chain_sweep_v3.sh. After SWEEPV3_DONE.
cd ~/rga_evict; PY=~/venv35/bin/python; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T() { echo "$1 sweepv3b $(date +%s) $(date +%T)" >> gsm/times_4bgsm.log; }
die() { echo "SWEEPV3B_FAILED $1" >> gsm/chain.log; exit 1; }
while ! grep -qx SWEEPV3_DONE gsm/chain.log; do grep -q "^SWEEPV3_FAILED" gsm/chain.log && exit 1; sleep 60; done
MID=$(seq -s, 9 20); M=8B; C=ckpt_idx/study8b; R=protocol/results/study8b; GF=gsm/eval8b_L4k_d2_18.jsonl
E="$PY -W ignore eval_sparse.py --model Qwen/Qwen3-8B --items 0-999 --batch 64 --maxn 4096 --ctx 4096 --W 64"
DIAG=RR0=$C/rr_s0.pt,DD0=$C/dd3_s0.pt,RR1=$C/rr_s1.pt,DD1=$C/dd3_s1.pt
done_() { [ -f $R/$1.log ] && grep -q "vs full" $R/$1.log; }
fin() { grep -q "vs full" $R/$1.log || die ${M}_$1; T ${M}_$1; }
done_ sw3_gsm_k32kb192 || { KBIG_LAYERS=$MID KBIG=192 $E --dataset gsm8k --k 32 --full_from $GF --rows full,$DIAG --out $R/sw3_gsm_k32kb192.jsonl > $R/sw3_gsm_k32kb192.log 2>&1; fin sw3_gsm_k32kb192; }
done_ sw3_gsm_k112 || { $E --dataset gsm8k --k 112 --full_from $GF --rows full,$DIAG --out $R/sw3_gsm_k112.jsonl > $R/sw3_gsm_k112.log 2>&1; fin sw3_gsm_k112; }
echo SWEEPV3B_DONE >> gsm/chain.log
