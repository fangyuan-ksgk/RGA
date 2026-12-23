#!/bin/bash
# plan steps 1/3 (4B): RGA labels (label-rga) and DSA attention-mass labels (label-attn) for the phase-1 train and val traces
cd ~/rga_evict; PY=~/venv35/bin/python; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T() { echo "$1 p1label4b $(date +%s) $(date +%T)" >> gsm/times_4bgsm.log; }
while ! grep -qx P1GEN4B_DONE gsm/chain.log; do sleep 60; done
A="--model Qwen/Qwen3-4B --max_len 4096 --W 64 --key_layer 26"
for sp in val train; do
  $PY -W ignore -m rga2.train label-attn $A --traces protocol/data/p1_traces_4b/$sp --out protocol/data/p1_attn_4b/$sp > protocol/data/p1_attn_4b_$sp.log 2>&1; T attn_${sp}_end
  $PY -W ignore -m rga2.train label-rga  $A --traces protocol/data/p1_traces_4b/$sp --out protocol/data/p1_labels_4b/$sp > protocol/data/p1_labels_4b_$sp.log 2>&1; T rga_${sp}_end
  if [ $sp = val ]; then
    echo P1LABEL4B_VAL_DONE >> gsm/chain.log
    # plan step 2 on the val split, before the long train-split labelling
    $PY -W ignore protocol/oracle_compare.py --model Qwen/Qwen3-4B --traces protocol/data/p1_traces_4b/val --rga_labels protocol/data/p1_labels_4b/val --ks 64,128 --out protocol/results/oracle_4b.jsonl > protocol/results/oracle_4b.log 2>&1; T oracle_end
    echo ORACLE4B_DONE >> gsm/chain.log
  fi
done
echo P1LABEL4B_DONE >> gsm/chain.log
