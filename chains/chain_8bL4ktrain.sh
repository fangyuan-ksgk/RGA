#!/bin/bash
# Length-matched 8B: the 8B indexer used at L=4096 so far (gsm_8b_onl4k) was trained on 2048 traces. Redo as 4B L4:
# vLLM traces at 4096 (GSM8K train 0-4199 -> 4000), phase 2 label-free 2000 steps --max_len 4096, eval L=4096.
cd ~/rga_evict; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T() { echo "$1 8bL4ktrain $(date +%s) $(date +%T)" >> gsm/times_4bgsm.log; }
T gen_start
[ -f gsm/gen_8b_L4k.jsonl ] || ~/venv_vllm/bin/python gen_vllm.py --model Qwen/Qwen3-8B --dataset gsm8ktrain --items 0-4199 --maxn 4096 --out gsm/gen_8b_L4k.jsonl > gsm/gen_8b_L4k.log 2>&1
python -m rga2.jsonl_to_traces gsm/gen_8b_L4k.jsonl gsm/traces_8b_L4k --model Qwen/Qwen3-8B --max_len 4096 --limit 4000 > gsm/traces_8b_L4k.log 2>&1
T gen_end
P2="python -m rga2.train phase2 --model Qwen/Qwen3-8B --labels gsm/labelsA_0_6b --onpolicy gsm/traces_8b_L4k --onp_frac 1.0 --max_len 4096 --init ckpt_idx/s8_kmix_XL.pt --key_layer 26 --k_mix --kmin 8 --kmax 16 --steps 2000 --out ckpt_idx/gsm_8b_L4k.pt"
$P2 > gsm/p2_8b_L4k.log 2>&1 || { echo "retry with P2_CKPT=1" >> gsm/p2_8b_L4k.log; P2_CKPT=1 $P2 > gsm/p2_8b_L4k_ckpt.log 2>&1; }
T p2_end
A="--model Qwen/Qwen3-8B --dataset gsm8k --items 0-999 --batch 64 --maxn 4096 --ctx 4096 --W 16 --k 112 --full_from gsm/eval8b_L4k_d2_18.jsonl --rows full,L8=ckpt_idx/gsm_8b_L4k.pt"
KBIG_LAYERS=$(seq -s, 9 20) KBIG=512 python eval_sparse.py $A --out gsm/eval8b_L4k_l8_k112_kb512_9_20.jsonl > gsm/eval8b_L4k_l8_k112_kb512_9_20.log 2>&1
python eval_sparse.py $A --out gsm/eval8b_L4k_l8_k112.jsonl > gsm/eval8b_L4k_l8_k112.log 2>&1
T eval_end
echo 8BL4KTRAIN_DONE >> gsm/chain.log
