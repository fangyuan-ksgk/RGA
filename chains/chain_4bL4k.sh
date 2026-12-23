#!/bin/bash
# GSM8K at L=2048 truncates many answers (8B full: 54.4% at 2048, 87.3% at 4096), and the "sparse beats full" cases flip at 4096.
# (1) diagnostic: 4B per-layer config (G4K, 11-18 k112) at L=4096 vs full.
# (2) length-matched L=4096 pipeline on 4B: vLLM traces (4096), phase 2 label-free 2000 steps --max_len 4096, eval L=4096 per-layer k112.
cd ~/rga_evict; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T() { echo "$1 4bL4k $(date +%s) $(date +%H:%M:%S)" >> gsm/times_4bgsm.log; }
A="--model Qwen/Qwen3-4B --dataset gsm8k --items 0-999 --batch 64 --maxn 4096 --ctx 4096 --k 56 --W 16"
T start
KBIG_LAYERS=$(seq -s, 11 18) KBIG=112 python eval_sparse.py $A --rows full,G4K=ckpt_idx/gsm_4b_onl4k.pt --out gsm/eval4b_L4k_kbig112.jsonl > gsm/eval4b_L4k_kbig112.log 2>&1
T diag_end
~/venv_vllm/bin/python gen_vllm.py --model Qwen/Qwen3-4B --dataset gsm8ktrain --items 0-4199 --maxn 4096 --out gsm/gen_4b_L4k.jsonl > gsm/gen_4b_L4k.log 2>&1
python -m rga2.jsonl_to_traces gsm/gen_4b_L4k.jsonl gsm/traces_4b_L4k --model Qwen/Qwen3-4B --max_len 4096 --limit 4000 > gsm/traces_4b_L4k.log 2>&1
T gen_end
python -m rga2.train phase2 --model Qwen/Qwen3-4B --labels gsm/labelsA_0_6b --onpolicy gsm/traces_4b_L4k --onp_frac 1.0 --max_len 4096 --init ckpt_idx/s4_kmix_k8.pt --key_layer 26 --k_mix --kmin 8 --kmax 16 --steps 2000 --out ckpt_idx/gsm_4b_L4k.pt > gsm/p2_4b_L4k.log 2>&1 || P2_CKPT=1 python -m rga2.train phase2 --model Qwen/Qwen3-4B --labels gsm/labelsA_0_6b --onpolicy gsm/traces_4b_L4k --onp_frac 1.0 --max_len 4096 --init ckpt_idx/s4_kmix_k8.pt --key_layer 26 --k_mix --kmin 8 --kmax 16 --steps 2000 --out ckpt_idx/gsm_4b_L4k.pt > gsm/p2_4b_L4k_ckpt.log 2>&1
T p2_end
KBIG_LAYERS=$(seq -s, 11 18) KBIG=112 python eval_sparse.py $A --rows full,L4=ckpt_idx/gsm_4b_L4k.pt --full_from gsm/eval4b_L4k_kbig112.jsonl --out gsm/eval4b_L4k_l4_kbig112.jsonl > gsm/eval4b_L4k_l4_kbig112.log 2>&1
T eval_end
echo "4BL4K_DONE" >> gsm/chain.log
