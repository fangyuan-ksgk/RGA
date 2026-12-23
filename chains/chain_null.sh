cd ~/rga_evict; export GA_GSUM=1 P2_CKPT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; PY=~/venv35/bin/python; C=ckpt_idx/study4b
$PY -W ignore analysis/shap_gradcheck.py --null --M 32 --ckpts P1R=$C/p1_rga_eval.pt $1 --out ${2:-analysis/shap_gradcheck}.jsonl > ${2:-analysis/shap_gradcheck}.null32.log 2>&1; echo exit $?
$PY -W ignore analysis/lt_gradcheck.py --null --M 32 --ckpts P1R=$C/p1_rga_eval.pt $1 --out ${2:-analysis/lt_gradcheck}.jsonl > ${2:-analysis/lt_gradcheck}.nulllt32.log 2>&1; echo exit $?
grep -hE "==|KL|Error" ${2:-analysis/shap_gradcheck}.null32.log ${2:-analysis/lt_gradcheck}.nulllt32.log
