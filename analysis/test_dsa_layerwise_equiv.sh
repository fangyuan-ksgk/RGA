#!/bin/bash
# agy-approved (2026-12-01): 3-step 8B DSA phase 2, seed 1, P2_LAYERWISE=0 vs 1 (all else as chain_code_v2.sh); then compare params.
cd ~/rga_evict; PY=~/venv35/bin/python; O=${1:?outdir}; mkdir -p $O
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True GA_GSUM=1 P2_IDXCKPT=1 P2_CKPT=1
P2="$PY -W ignore -m rga2.train phase2 --model Qwen/Qwen3-8B --labels gsm/labelsA_0_6b --onpolicy gsm/traces_8b_taco_v2 --onp_frac 1.0 --max_len 8192 --key_layer 26 --k_mix --kmin 8 --kmax 16 --steps 3 --train_W 16 --init ckpt_idx/study8b/p1_dsa.pt --dsa --seed 1"
for lw in 0 1; do P2_LAYERWISE=$lw $P2 --out $O/lw$lw.pt > $O/lw$lw.log 2>&1 || { echo FAIL lw$lw; tail -5 $O/lw$lw.log; exit 1; }; done
grep -h "DSA-loss" $O/lw0.log $O/lw1.log
$PY - $O <<'P'
import sys,torch; O=sys.argv[1]
a=torch.load(f"{O}/lw0.pt",weights_only=False); b=torch.load(f"{O}/lw1.pt",weights_only=False)
m=0.; n=0
for sa,sb in zip(a["states"],b["states"]):
    for k in sa:
        if torch.is_tensor(sa[k]) and sa[k].is_floating_point(): m=max(m,(sa[k].float()-sb[k].float()).abs().max().item()); n+=1
print("tensors compared",n,"max abs param diff",m)
P
