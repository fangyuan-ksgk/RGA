#!/bin/bash
# plan steps 1-2 (8B): same item list, own 8B traces, attn + RGA labels (val first, then oracle, then train)
cd ~/rga_evict; PY=~/venv35/bin/python; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T() { echo "$1 p1_8b $(date +%s) $(date +%T)" >> gsm/times_4bgsm.log; }
while ! grep -qx DYN4B3_DONE gsm/chain.log; do sleep 60; done
D=protocol/data
[ -f $D/p1_traces_8b/manifest.json ] || {
  ~/venv_vllm/bin/python protocol/gen_p1.py --model Qwen/Qwen3-8B --out $D/p1_gen_8b.jsonl > $D/p1_gen_8b.log 2>&1; T gen_end
  $PY -W ignore protocol/p1_to_traces.py $D/p1_gen_8b.jsonl $D/p1_traces_8b --model Qwen/Qwen3-8B > $D/p1_traces_8b.log 2>&1; T traces_end; }
echo P1GEN8B_DONE >> gsm/chain.log
A="--model Qwen/Qwen3-8B --max_len 4096 --W 64 --key_layer 26"
for sp in val train; do
  $PY -W ignore -m rga2.train label-attn $A --traces $D/p1_traces_8b/$sp --out $D/p1_attn_8b/$sp > $D/p1_attn_8b_$sp.log 2>&1; T attn_${sp}_end
  $PY -W ignore -m rga2.train label-rga  $A --traces $D/p1_traces_8b/$sp --out $D/p1_labels_8b/$sp > $D/p1_labels_8b_$sp.log 2>&1; T rga_${sp}_end
  if [ $sp = val ]; then
    echo P1LABEL8B_VAL_DONE >> gsm/chain.log
    $PY -W ignore protocol/oracle_compare.py --model Qwen/Qwen3-8B --traces $D/p1_traces_8b/val --rga_labels $D/p1_labels_8b/val --ks 64,128 --out protocol/results/oracle_8b.jsonl > protocol/results/oracle_8b.log 2>&1; T oracle_end
    echo ORACLE8B_DONE >> gsm/chain.log
  fi
done
echo P1LABEL8B_DONE >> gsm/chain.log
