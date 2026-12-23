#!/bin/bash
# APIGen on Qwen3-8B: chain_apigen.sh with only model and paths changed (2026-12-22). Same budgets as 4B, so the keys/layer rungs match.
# Data: apigen_data.py (agy-reviewed 2026-12-12): test = items 0-999 of the seed-0 shuffle; train = the rest minus test-duplicate queries.
# 1) Full attention on APIGen test 0-999: W 64, budget A (k32 + kb256 on layers 9-20), maxn = ctx = 8192, batch 32.
# 2) Indexer error vs offline RGA (as the LCB run): 100 traces from full attention's closed test outputs, offline RGA labels
#    (label-rga, W 64), analysis/indexer_error.py at k 64,128 with the existing 4B checkpoints (P1 eval ckpts, GSM8K v3, code v3).
# 3) Phase-2 training data: each model's own vLLM generations on train items 0-4999 (agy: 0-4399 would yield < 4000 at the smoke-test keep rate) (greedy, maxn = ctx = 8192), traces kept only if
#    they close </think>, contain a <tool_call> after it, stop by EOS and fit untruncated (--require_toolcall); first 4000.
# 4) Phase 2 exactly as code v3 (chain_code3.sh): from p1_rga / p1_dsa, 2000 steps, K 8-16, k-mix, max_len 8192, onp_frac 1.0,
#    RGA target top-16 (default), DSA --dsa_topk 16, seeds 0/1.
# 5) Eval the four APIGen-trained checkpoints on test 0-999 at budget A, full row reused (same batch -> deterministic).
# 5b) Min-key ladder at 131 / 98 / 76 / 69 keys/layer (the v3 sweep rungs).
# 6) Indexer error again, adding the APIGen-trained checkpoints (seed 0).
cd ~/rga_evict; PY=~/venv35/bin/python; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
die() { echo "APIGEN8B_FAILED $1" >> gsm/chain.log; exit 1; }
T() { echo "$1 apigen $(date +%s) $(date +%T)" >> gsm/times_4bgsm.log; }
M=8B; m=8b; C=ckpt_idx/study$m; R=protocol/results/study$m; D=analysis/apigen8b
E0="$PY -W ignore eval_sparse.py --model Qwen/Qwen3-$M --batch 32 --maxn 8192 --ctx 8192 --W 64 --items 0-999 --dataset apigen"; E="$E0 --k 32"
MID=$(seq -s, 9 20)
# 1
grep -q "full" $R/apigen_full_A.log 2>/dev/null && [ $(wc -l < $R/apigen_full_A.jsonl) -ge 1000 ] || { KBIG_LAYERS=$MID KBIG=256 $E --rows full --out $R/apigen_full_A.jsonl > $R/apigen_full_A.log 2>&1 || die eval_full; T ${M}_full; }
# 2
CK0="P1R=$C/p1_rga_eval.pt,P1D=$C/p1_dsa_eval.pt,RR=$C/rr_s0.pt,DD3=$C/dd3_s0.pt,RRC3=$C/rrc3_s0.pt,DDC3=$C/ddc3_s0.pt"
export GA_GSUM=1 P2_CKPT=1   # memory only, same math
[ -d $D/traces ] || $PY -W ignore analysis/apigen_traces.py $R/apigen_full_A.jsonl $D/traces --n 100 > $D.traces.log 2>&1 || die traces
[ $(ls $D/labels 2>/dev/null | wc -l) -ge 100 ] || $PY -W ignore -m rga2.train label-rga --model Qwen/Qwen3-$M --max_len 8192 --W 64 --key_layer 26 --traces $D/traces --out $D/labels > $D.labels.log 2>&1 || die labels
$PY -W ignore analysis/indexer_error.py --model Qwen/Qwen3-$M --traces $D/traces --rga_labels $D/labels --dataset apigen --max_len 8192 --ks 16,32,64,128 \
  --ckpts $CK0 --out analysis/indexer_error_8b_apigen.jsonl > analysis/indexer_error_8b_apigen.log 2>&1 || die idxerr; T ${M}_idxerr
echo APIGEN8B_IDXERR_DONE >> gsm/chain.log
unset GA_GSUM P2_CKPT
# 3
G=gsm/gen_${m}_apigen.jsonl; TR=gsm/traces_${m}_apigen
[ -f $G.done ] || { ~/venv_vllm/bin/python gen_vllm.py --model Qwen/Qwen3-$M --dataset apigentrain --items 0-4999 --maxn 8192 --ctx 8192 --out $G > ${G%.jsonl}.log 2>&1 && touch $G.done || die gen; T ${M}_gen; }
[ -d $TR ] && [ $(ls $TR | wc -l) -ge 4000 ] || $PY -m rga2.jsonl_to_traces $G $TR --model Qwen/Qwen3-$M --max_len 8192 --require_toolcall --limit 4000 > $TR.log 2>&1 || die traces_train
[ $(ls $TR | wc -l) -ge 4000 ] || die too_few_traces
# 4
export GA_GSUM=1 P2_IDXCKPT=1 P2_LAYERWISE=1 P2_CKPT=1   # memory only; same math
P2="$PY -W ignore -m rga2.train phase2 --model Qwen/Qwen3-$M --labels gsm/labelsA_0_6b --onpolicy $TR --onp_frac 1.0 --max_len 8192 --key_layer 26 --k_mix --kmin 8 --kmax 16 --steps 2000"
p2() { [ -f $C/$1.pt ] && return; $P2 --init $2 $3 --seed $4 --out $C/$1.pt > $R/$1.log 2>&1 && [ -f $C/$1.pt ] || die ${M}_$1; T ${M}_$1; }
p2 rra3_s0 $C/p1_rga.pt ""                    0
p2 dda3_s0 $C/p1_dsa.pt "--dsa --dsa_topk 16" 0
p2 rra3_s1 $C/p1_rga.pt ""                    1
p2 dda3_s1 $C/p1_dsa.pt "--dsa --dsa_topk 16" 1
unset GA_GSUM P2_IDXCKPT P2_LAYERWISE P2_CKPT
echo APIGEN8B_TRAIN_DONE >> gsm/chain.log
# 5
grep -q "vs full" $R/apigen3_A.log 2>/dev/null || { KBIG_LAYERS=$MID KBIG=256 $E --full_from $R/apigen_full_A.jsonl \
  --rows full,RRA0=$C/rra3_s0.pt,DDA0=$C/dda3_s0.pt,RRA1=$C/rra3_s1.pt,DDA1=$C/dda3_s1.pt --out $R/apigen3_A.jsonl > $R/apigen3_A.log 2>&1; }
grep -q "vs full" $R/apigen3_A.log && [ $(wc -l < $R/apigen3_A.jsonl) -ge 1000 ] || die eval; T ${M}_eval
# 5b) min-key ladder (fixed before results; agy: contexts are short, budget A may tie): the v3 sweep rungs 131 / 98 / 76 / 69 keys
D4=full,RRA0=$C/rra3_s0.pt,DDA0=$C/dda3_s0.pt,RRA1=$C/rra3_s1.pt,DDA1=$C/dda3_s1.pt
lad() { grep -q "vs full" $R/$1.log 2>/dev/null && return; if [ -n "$3" ]; then KBIG_LAYERS=$MID KBIG=$3 $E0 --k $2 --full_from $R/apigen_full_A.jsonl --rows $D4 --out $R/$1.jsonl > $R/$1.log 2>&1;
  else $E0 --k $2 --full_from $R/apigen_full_A.jsonl --rows $D4 --out $R/$1.jsonl > $R/$1.log 2>&1; fi
  grep -q "vs full" $R/$1.log && [ $(wc -l < $R/$1.jsonl) -ge 1000 ] || die $1; T ${M}_$1; }
lad apigen3_k32kb128 32 128   # 131
lad apigen3_k16kb64  16 64    # 98
lad apigen3_k8kb16   8  16    # 76
lad apigen3_k4       4        # 69
# 6
export GA_GSUM=1 P2_CKPT=1
$PY -W ignore analysis/indexer_error.py --model Qwen/Qwen3-$M --traces $D/traces --rga_labels $D/labels --dataset apigen --max_len 8192 --ks 16,32,64,128 \
  --ckpts RR=$C/rr_s0.pt,DD3=$C/dd3_s0.pt,RRA=$C/rra3_s0.pt,DDA=$C/dda3_s0.pt --out analysis/indexer_error_8b_apigen_trained.jsonl > analysis/indexer_error_8b_apigen_trained.log 2>&1 || die idxerr2
echo APIGEN_8B_DONE >> gsm/chain.log
