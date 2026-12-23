"""Ablation 6: analytic FLOPs of one phase-2 step, RGA (online GA) vs DSA (--dsa), averaged over the phase-2 on-policy traces.
LM weights are frozen, so backward computes input gradients only (~1x the forward matmuls, no weight grads). Attention is
counted causally (T^2/2 pairs). Common to both arms: the dense teacher pass (Trace) and the sparse forward of layers L0..
RGA adds: backward through layers L0.. (linears 1x, attention dq/dk/dv + gate-gradient G = 2x forward) and the LM head fwd+bwd
on generated rows. DSA adds: per sparse layer, the full attention probabilities of every row (QK^T, all heads, causal).
The indexer (4 heads x 64, scores on all causal pairs, fwd+bwd) is the same in both arms.
  ~/venv35/bin/python protocol/p2_flops.py gsm/traces_4b_L4k Qwen/Qwen3-4B"""
import sys, glob, json, torch
from transformers import AutoConfig
d_, model = sys.argv[1], sys.argv[2]; L0 = 2
c = AutoConfig.from_pretrained(model)
d, L, I, H, Hk, D, V = c.hidden_size, c.num_hidden_layers, c.intermediate_size, c.num_attention_heads, c.num_key_value_heads, c.head_dim, c.vocab_size
lin = 2 * (d * H * D + 2 * d * Hk * D + H * D * d + 3 * d * I)      # forward matmul FLOPs per token per layer
att = 2 * H * D                                                   # x T^2 (causal QK^T + AV): forward attention per layer
nS = L - L0; ix = 4 * 64
tot = dict(common=0., rga=0., dsa=0.); n = 0
for f in sorted(glob.glob(f"{d_}/*.pt")):
    ex = torch.load(f, weights_only=False); T = min(len(ex["ids"]), 4096); G = T - ex["P_prompt"]
    dense = L * (lin * T + att * T * T) + 2 * d * V * G
    sparse_fwd = nS * (lin * T + att * T * T)
    index = nS * 3 * (2 * 2 * d * ix * T + ix * T * T)             # q,k projections + causal scores, fwd + 2x bwd
    tot["common"] += dense + sparse_fwd + index
    tot["rga"] += nS * (lin * T + 2 * att * T * T) + 2 * (2 * d * V * G)
    tot["dsa"] += nS * (H * D * T * T)                            # causal QK^T, all heads, every row
    n += 1
r = (tot["common"] + tot["rga"]) / n; s = (tot["common"] + tot["dsa"]) / n
out = dict(model=model, traces=n, rga_tflop_per_step=round(r / 1e12, 1), dsa_tflop_per_step=round(s / 1e12, 1), ratio=round(r / s, 3),
           dsa_steps_at_rga_flops=round(2000 * r / s), rga_steps_at_dsa_flops=round(2000 * s / r))
print(json.dumps(out))
