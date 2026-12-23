"""Lightning-indexer-style key scorer (same functional form as DeepSeek-V3.2 DSA), one per sparse layer:

    score[t, s] = sum_h  w[t, h] * ReLU( q[t, h] . k[s] / sqrt(d) )

    q[t] = RoPE( Wq n(r_{t-1}) + Wq2 n(x_t) ),   w[t] = ( Ww n(r_{t-1}) + Ww2 n(x_t) ) / sqrt(H)
    k[s] = RoPE( Wk n(r_s)    [+ Wk2 n(x_s)  if k_mix] )

r = dense residual state entering the "key layer" (layer 20 for 0.6B, 26 for 4B/8B); the query side uses the
previous token's r because the current token's deep state does not exist yet when layer l runs.
x = state entering THIS layer in the sparse forward. RoPE on the first `rope_dims` dims only (base 1e6).
Parameter names match the original indexer.py so old checkpoints load unchanged."""
import math
import torch
import torch.nn as nn
import torch.utils.checkpoint


class Indexer(nn.Module):
    def __init__(self, d_model, n_heads=4, d=64, rope_dims=32, base=1e6, key_layer=20, k_mix=False, **_old_cfg):
        super().__init__()
        self.cfg = dict(d_model=d_model, n_heads=n_heads, d=d, rope_dims=rope_dims, base=base, key_layer=key_layer,
                        k_mix=k_mix, q_layer=key_layer, q_lag=1, q_mix=True, L0=2)   # last 4: old-format compat
        self.nh, self.d, self.rd = n_heads, d, rope_dims
        self.norm, self.wq, self.ww = nn.RMSNorm(d_model), nn.Linear(d_model, n_heads * d, bias=False), nn.Linear(d_model, n_heads, bias=False)
        self.norm2, self.wq2, self.ww2 = nn.RMSNorm(d_model), nn.Linear(d_model, n_heads * d, bias=False), nn.Linear(d_model, n_heads, bias=False)
        self.knorm, self.wk = nn.RMSNorm(d_model), nn.Linear(d_model, d, bias=False)
        if k_mix:
            self.knorm2, self.wk2 = nn.RMSNorm(d_model), nn.Linear(d_model, d, bias=False)
            nn.init.zeros_(self.wk2.weight)                                    # starts as the plain indexer
        self.register_buffer("inv", 1.0 / base ** (torch.arange(0, rope_dims, 2).float() / rope_dims), persistent=False)

    def rope(self, x, pos):
        """x [..., d] (or [..., H, d] with pos broadcast over H) ; interleaved pairs on the first rope_dims dims."""
        f = pos.float()[..., None] * self.inv
        cos, sin = f.cos(), f.sin()
        while cos.dim() < x.dim(): cos, sin = cos.unsqueeze(-2), sin.unsqueeze(-2)
        xr, xp = x[..., :self.rd], x[..., self.rd:]
        x1, x2 = xr[..., ::2], xr[..., 1::2]
        xr = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)
        return torch.cat([xr, xp], -1)

    def query(self, r_prev, x, pos):
        """r_prev, x [N, d_model] -> q [N, H, d], w [N, H]."""
        a, b = self.norm(r_prev), self.norm2(x)
        q = (self.wq(a) + self.wq2(b)).view(-1, self.nh, self.d)
        w = (self.ww(a) + self.ww2(b)) / math.sqrt(self.nh)
        return self.rope(q, pos), w

    def key(self, r, x, pos):
        """r, x [N, d_model] -> k [N, d]. x is ignored unless k_mix."""
        kp = self.wk(self.knorm(r))
        if self.cfg["k_mix"]: kp = kp + self.wk2(self.knorm2(x))
        return self.rope(kp, pos)

    def logits(self, q, w, k):
        """q [N, H, d], w [N, H], k [S, d] -> [N, S]."""
        f = lambda q_, w_, k_: torch.einsum("nh,nhs->ns", w_, torch.relu(torch.einsum("nhd,sd->nhs", q_, k_) / math.sqrt(self.d)))
        if torch.is_grad_enabled() and self.nh * q.shape[0] * k.shape[0] > 4 * 4096 * 4096 and (q.requires_grad or w.requires_grad):   # wide indexers or T>4096 (same gradients): don't keep the [N,H,S] relu input for backward (OOM at T=4096, H=16, 34 layers)
            return torch.utils.checkpoint.checkpoint(f, q, w, k, use_reentrant=False)
        return f(q, w, k)

    def score(self, r, x, pos):
        """Teacher-forced scores for a whole sequence: r = deep dense states [T, d_model] (unlagged), x = states entering
        this layer [T, d_model] -> [T, T] (caller masks to candidates)."""
        r_prev = torch.cat([r[:1], r[:-1]])
        q, w = self.query(r_prev, x, pos)
        return self.logits(q, w, self.key(r, x, pos))


def load_indexers(path, device="cuda"):
    """-> (layers, [Indexer per layer]). Accepts phase-2 (per-layer) checkpoints, old or new."""
    ck = torch.load(path, weights_only=False, map_location="cpu")
    cfg = {k: v for k, v in ck["cfg"].items() if k in ("d_model", "n_heads", "d", "rope_dims", "base", "key_layer", "k_mix")}
    nets = []
    for sd in ck["states"]:
        n = Indexer(**cfg); n.load_state_dict({k: v.float() for k, v in sd.items()}); nets.append(n.to(device).eval())
    return list(ck["segs"]), nets
