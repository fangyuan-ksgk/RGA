cd ~/rga_evict; export GA_GSUM=1 P2_CKPT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; PY=~/venv35/bin/python; O=analysis/shap_gradcheck; C=ckpt_idx/study4b
$PY -W ignore $O.py --M 4 --ckpts P1R=$C/p1_rga_eval.pt --out $O.jsonl > $O.m4.log 2>&1; echo exit $?
$PY -W ignore $O.py --M 32 --ckpts P1R=$C/p1_rga_eval.pt,RRA=$C/rra3_s0.pt --out $O.jsonl > $O.m32.log 2>&1; echo exit $?
grep -hE "==|KL|Error" $O.m4.log $O.m32.log
