#!/bin/bash
# Step 7 re-run with the four bugs found by agy (Gemini) fixed (user decision 2026-11-30: code step first, then steps 4-5):
#   fix 1  --train_W 16 for RGA and DSA (eval window is 16; was trained at 64)
#   fix 2  RGA online target = top-128 of -G (--target_k 128; was cut to --kmax = 16)
#   fix 3  RGA target only keys with -G > 0; rows with none unsupervised (--pos_target; all-zero rows were supervised)
#   fix 4  traces: generation cap = maxn + longest prompt (was maxn + 512); keep only finished outputs (</think> + code block,
#          untruncated within 8192 tokens): --require_code. All 7033 TACO prompts generated (prompt + output capped at 8192, --ctx),
#          so enough traces survive (~44% in a 16-prompt test).
# Robustness (agy review): stages write .done sentinels only on success; any failure stops the chain (no DONE marker).
# Everything else as chain_code.sh: same P1 checkpoints (trained at W=64; phase 1 re-run comes with steps 4-5), 2000 steps, K 8-16,
# k-mix, max_len 8192, diagonal cells, seeds 0/1; LCB 0-999 at 8192 tokens, budget A, full row reused from dom_lcb8k_A.
cd ~/rga_evict; PY=~/venv35/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True GA_GSUM=1 P2_IDXCKPT=1 P2_LAYERWISE=1 P2_CKPT=1   # memory only; same math
T() { echo "$1 code_v2 $(date +%s) $(date +%T)" >> gsm/times_4bgsm.log; }
die() { echo "CODE2_FAILED $1" >> gsm/chain.log; exit 1; }
MID=$(seq -s, 9 20)
run() { M=$1; K=$2; KB=$3; m=${M,,}; C=ckpt_idx/study$m; R=protocol/results/study$m
  G=gsm/gen_${m}_taco_v2.jsonl; TR=gsm/traces_${m}_taco_v2
  [ -f $G.done ] || { rm -f $G; ~/venv_vllm/bin/python gen_vllm.py --model Qwen/Qwen3-$M --dataset tacotrain --items 0-7032 --maxn 8192 --ctx 8192 --out $G > ${G%.jsonl}.log 2>&1 \
      && grep -q "^generated" ${G%.jsonl}.log || die ${M}_gen; touch $G.done; T ${M}_gen; }
  [ -f $TR.done ] || { rm -rf $TR; $PY -m rga2.jsonl_to_traces $G $TR --model Qwen/Qwen3-$M --max_len 8192 --require_code > $TR.log 2>&1 \
      && [ $(ls $TR | wc -l) -ge 1000 ] || die ${M}_traces; touch $TR.done; }
  P2="$PY -W ignore -m rga2.train phase2 --model Qwen/Qwen3-$M --labels gsm/labelsA_0_6b --onpolicy $TR --onp_frac 1.0 --max_len 8192 --key_layer 26 --k_mix --kmin 8 --kmax 16 --steps 2000 --train_W 16"
  p2() { [ -f $C/$1.pt ] || { $P2 --init $2 $3 --seed $4 --out $C/$1.pt > $R/$1.log 2>&1 && [ -f $C/$1.pt ] || die ${M}_$1; }; T ${M}_$1; }
  p2 rrc2_s0 $C/p1_rga.pt "--target_k 128 --pos_target" 0
  p2 ddc2_s0 $C/p1_dsa.pt --dsa 0
  p2 rrc2_s1 $C/p1_rga.pt "--target_k 128 --pos_target" 1
  p2 ddc2_s1 $C/p1_dsa.pt --dsa 1
  [ -f $R/code2_lcb8k_A.log ] && grep -q "vs full" $R/code2_lcb8k_A.log || { KBIG_LAYERS=$MID KBIG=$KB $PY -W ignore eval_sparse.py --model Qwen/Qwen3-$M --batch 32 --maxn 8192 --ctx 8192 --W 16 --items 0-999 --dataset lcb --k $K --full_from $R/dom_lcb8k_A.jsonl \
      --rows full,RRC0=$C/rrc2_s0.pt,DDC0=$C/ddc2_s0.pt,RRC1=$C/rrc2_s1.pt,DDC1=$C/ddc2_s1.pt --out $R/code2_lcb8k_A.jsonl > $R/code2_lcb8k_A.log 2>&1; grep -q "vs full" $R/code2_lcb8k_A.log || die ${M}_eval; T ${M}_code2_eval; }; }
run 4B 32 256
echo CODE2_4B_DONE >> gsm/chain.log
run 8B 16 128
echo CODE2_DONE >> gsm/chain.log
