#!/bin/bash
# TACO test (user 2026-12-23: "validate on TACO test", "for both model"): the in-distribution test of the TACO-trained indexers; no training.
# Items: gsm/tacotest_items.json (protocol/make_taco_test.py; filters blind to model outputs), all of them.
# Step 1: budget A as LCB: 4B k32 + kb256 (176 keys/layer), then 8B k16 + kb128 (120.5). Same settings as code3_lcb16k_A:
#         W 64, maxn = ctx = 16384, batch 16, full attention + v3 code checkpoints (rrc3/ddc3, seeds 0/1).
# Step 2: smaller budgets, fixed before any result: 98 (k16 + kb64) and 76 (k8 + kb16) keys/layer, 4B then 8B; full row reused from step 1.
# Starts after the 8B APIGen chain. Restartable: eval_sparse skips finished items.
cd ~/rga_evict; PY=~/venv35/bin/python; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
die() { echo "TACOTEST_FAILED $1" >> gsm/chain.log; exit 1; }
T() { echo "$1 tacotest $(date +%s) $(date +%T)" >> gsm/times_4bgsm.log; }
while ! grep -qx APIGEN_8B_DONE gsm/chain.log; do grep -q "^APIGEN8B_FAILED" gsm/chain.log && break; sleep 60; done
N=$($PY -c 'import json; print(len(json.load(open("gsm/tacotest_items.json"))["items"]))') && [ "$N" -ge 500 ] || die items
MID=$(seq -s, 9 20)
ev() { M=$1; NAME=$2; K=$3; KB=$4; FF=$5; m=${M,,}; C=ckpt_idx/study$m; R=protocol/results/study$m
  grep -q "vs full" $R/$NAME.log 2>/dev/null && [ $(wc -l < $R/$NAME.jsonl) -eq $N ] && return
  KBIG_LAYERS=$MID KBIG=$KB $PY -W ignore eval_sparse.py --model Qwen/Qwen3-$M --batch 16 --maxn 16384 --ctx 16384 --W 64 --items 0-$((N-1)) --dataset tacotest --k $K ${FF:+--full_from $R/$FF.jsonl} \
    --rows full,RRC0=$C/rrc3_s0.pt,DDC0=$C/ddc3_s0.pt,RRC1=$C/rrc3_s1.pt,DDC1=$C/ddc3_s1.pt --out $R/$NAME.jsonl >> $R/$NAME.log 2>&1
  grep -q "vs full" $R/$NAME.log && [ $(wc -l < $R/$NAME.jsonl) -eq $N ] || die ${M}_$NAME; T ${M}_$NAME; }
ev 4B code3_taco_A 32 256; echo TACOTEST_4B_DONE >> gsm/chain.log
ev 8B code3_taco_A 16 128; echo TACOTEST_8B_DONE >> gsm/chain.log
ev 4B code3_taco_k16kb64 16 64 code3_taco_A
ev 4B code3_taco_k8kb16   8 16 code3_taco_A
ev 8B code3_taco_k16kb64 16 64 code3_taco_A
ev 8B code3_taco_k8kb16   8 16 code3_taco_A
echo TACOTEST_DONE >> gsm/chain.log
