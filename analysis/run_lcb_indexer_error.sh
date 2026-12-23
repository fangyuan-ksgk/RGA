#!/bin/bash
# Indexer error on real LCB code (4B), after analysis/indexer_error.py on the val code traces finishes. agy reviews before launch.
cd ~/rga_evict; PY=~/venv35/bin/python; C=ckpt_idx/study4b; D=analysis/lcb4b
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True GA_GSUM=1 P2_CKPT=1   # agy: memory only, same math (honoured by label-rga)
while pgrep -f "analysis/indexer_error.py" > /dev/null; do sleep 60; done
$PY -W ignore analysis/lcb_traces.py protocol/results/study4b/dom_lcb8k_A.jsonl $D/traces --n 20 > $D.traces.log 2>&1 || exit 1
$PY -W ignore -m rga2.train label-rga --model Qwen/Qwen3-4B --max_len 8192 --W 64 --key_layer 26 --traces $D/traces --out $D/labels > $D.labels.log 2>&1 || exit 1
$PY -W ignore analysis/indexer_error.py --model Qwen/Qwen3-4B --traces $D/traces --rga_labels $D/labels --dataset lcb --max_len 8192 --ks 64,128 \
  --ckpts RR=$C/rr_s0.pt,DD=$C/dd_s0.pt,RRC=$C/rrc_s0.pt,DDC=$C/ddc_s0.pt,RRC2=$C/rrc2_s0.pt,DDC2=$C/ddc2_s0.pt \
  --out analysis/indexer_error_4b_lcb.jsonl > analysis/indexer_error_4b_lcb.log 2>&1 || exit 1
echo LCBIDX_DONE >> gsm/chain.log
