#!/bin/bash
# agy's capacity check: recall of offline-RGA keys by P1R (trained on offline R) on 20 of its own TRAINING code traces, vs val.
cd ~/rga_evict; C=ckpt_idx/study4b
while pgrep -f "run_lcb_indexer_error.sh" > /dev/null; do sleep 60; done
~/venv35/bin/python -W ignore analysis/indexer_error.py --model Qwen/Qwen3-4B --traces protocol/data/p1_traces_4b/train --rga_labels protocol/data/p1_labels_4b/train \
  --dataset code --limit 20 --ks 64,128 --ckpts P1R=$C/p1_rga_eval.pt,RRC=$C/rrc_s0.pt,DDC=$C/ddc_s0.pt --out analysis/indexer_error_4b_code_train.jsonl > analysis/indexer_error_4b_code_train.log 2>&1 || exit 1
echo P1RTRAIN_DONE >> gsm/chain.log
