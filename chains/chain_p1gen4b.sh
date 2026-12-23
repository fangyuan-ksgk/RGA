#!/bin/bash
# plan step 1 (4B): generate the phase-1 corpus (6400 prompts), convert to traces (1250 train + 125 val per source)
cd ~/rga_evict; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T() { echo "$1 p1gen4b $(date +%s) $(date +%T)" >> gsm/times_4bgsm.log; }
while ! grep -qx PILOT4B_DONE gsm/chain.log; do sleep 60; done
~/venv_vllm/bin/python protocol/gen_p1.py --model Qwen/Qwen3-4B --out protocol/data/p1_gen_4b.jsonl > protocol/data/p1_gen_4b.log 2>&1; T gen_end
~/venv35/bin/python -W ignore protocol/p1_to_traces.py protocol/data/p1_gen_4b.jsonl protocol/data/p1_traces_4b --model Qwen/Qwen3-4B > protocol/data/p1_traces_4b.log 2>&1; T traces_end
echo P1GEN4B_DONE >> gsm/chain.log
