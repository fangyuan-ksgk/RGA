#!/bin/bash
# NESS test (user 2026-12-21), analysis only: 4B APIGen (97 traces, APIGen-trained ckpts) then 4B LCB (20 traces, code v3 ckpts). agy-reviewed.
cd ~/rga_evict; PY=~/venv35/bin/python; C=ckpt_idx/study4b
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True GA_GSUM=1 P2_CKPT=1   # memory only, same math
$PY -W ignore analysis/ness_test.py --model Qwen/Qwen3-4B --traces analysis/apigen4b/traces --rga_labels analysis/apigen4b/labels --dataset apigen --ks 32,64 \
  --ckpts RRA=$C/rra3_s0.pt,DDA=$C/dda3_s0.pt --out analysis/ness_4b_apigen.jsonl > analysis/ness_4b_apigen.log 2>&1 || { echo NESS_FAILED apigen >> gsm/chain.log; exit 1; }
$PY -W ignore analysis/ness_test.py --model Qwen/Qwen3-4B --traces analysis/lcb4b/traces --rga_labels analysis/lcb4b/labels --dataset lcb --ks 32,64 \
  --ckpts RRC3=$C/rrc3_s0.pt,DDC3=$C/ddc3_s0.pt --out analysis/ness_4b_lcb.jsonl > analysis/ness_4b_lcb.log 2>&1 || { echo NESS_FAILED lcb >> gsm/chain.log; exit 1; }
echo NESS_DONE >> gsm/chain.log
