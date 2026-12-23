"""Teacher-forced sparse forward with per-(query, key) gate gradients.

Setting: the whole KV cache is kept. Layers < L0 and prompt queries are dense. In every sparse layer l, generated
query t attends to   sink (token 0) + last W tokens + its selected keys   ("keep" mask, shared by the heads).

Gate gradient: multiply each exp(score[t,s]) inside the softmax by g[t,s] (g = 1 for kept pairs, 0 otherwise).
    G_l[t,s] = dL/dg[t,s] = sum_h p~[h,t,s] * ( dO[h,t] . v[h,s] - dO[h,t] . o[h,t] ),  p~ = exp(score - lse_kept)
is finite for masked pairs too, so ONE backward gives, for every layer and every candidate key, the first-order change
of the loss L = sum_t KL(p_full || p_sparse) from adding that key. -G large = adding the key helps."""
import math, os
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

CHUNK = 256


# ----------------------------------------------------------------------------------------------- masks / targets
def base_and_candidates(T, P, W, device="cuda"):
    """base[t,s]: always attended (sink + window). cand[t,s]: selectable keys. The prompt is SPARSE too (every query row,
    prompt or generated, sees sink + window + its indexer's top-k); P is only used elsewhere to decide where KL is measured."""
    i = torch.arange(T, device=device)
    causal = i[None] <= i[:, None]
    base = causal & ((i[None] == 0) | (i[:, None] - i[None] < W))
    cand = causal & ~base
    return base, cand


def keep_from_order(base, order, k):
    """base mask + the first k entries of a per-query key order [T, >=k] (-1 = padding)."""
    keep = base.clone(); sel = order[:, :k]; ok = sel >= 0
    rows = torch.arange(len(sel), device=sel.device)[:, None].expand_as(sel)
    keep[rows[ok], sel[ok]] = True
    return keep


def top_keys(score, allowed, n):
    """per-row top-n of score among allowed -> [T, n] key indices, -1 where fewer than n allowed."""
    v, i = torch.topk(score.masked_fill(~allowed, -float("inf")), min(n, score.shape[1]), -1)
    return torch.where(torch.isfinite(v), i, torch.full_like(i, -1))


def soft_target(order, cand, tau=16.):
    """order [Q, n], cand [Q, T]. Rank-decayed target: weight exp(-rank/tau) for each listed key, restricted to candidates, row-normalised."""
    r = torch.arange(order.shape[1], device=order.device).float().expand_as(order)
    wt = torch.exp(-r / tau) * (order >= 0)
    tgt = torch.zeros(cand.shape, device=order.device).scatter_add_(1, order.clamp_min(0), wt) * cand
    return tgt / tgt.sum(-1, keepdim=True).clamp_min(1e-9)


# ----------------------------------------------------------------------------------------------- gated attention
def _ga_fwd(qc, k, v, keepc, scale):
    """one query chunk, grouped layout (no K/V copies): qc [Hk, rep, c, D], k/v [Hk, T, D] fp32, keepc [c, Tk]."""
    s = torch.einsum("grcd,gsd->grcs", qc, k) * scale
    s = s.masked_fill(~keepc, -float("inf"))
    lse = torch.logsumexp(s, -1)
    return torch.einsum("grcs,gsd->grcd", (s - lse[..., None]).exp(), v), lse


def _ga_bwd(qc, k, v, dOc, oc, lsec, keepc, causalc, scale):
    s = torch.einsum("grcd,gsd->grcs", qc, k) * scale
    p_tilde = (s - lsec[..., None]).exp().masked_fill(~causalc, 0.)
    p = p_tilde.masked_fill(~keepc, 0.)
    dp_minus = torch.einsum("grcd,gsd->grcs", dOc, v) - (dOc * oc).sum(-1, keepdim=True)
    g = (p_tilde * dp_minus).sum((0, 1))                                   # gate gradient summed over heads [c, Tk]
    ds = p * dp_minus
    dq = torch.einsum("grcs,gsd->grcd", ds, k) * scale
    dk = torch.einsum("grcs,grcd->gsd", ds, qc) * scale
    dv = torch.einsum("grcs,grcd->gsd", p, dOc)
    return dq, dk, dv, g


_ga_fwd_c = torch.compile(_ga_fwd, dynamic=True)
_ga_bwd_c = torch.compile(_ga_bwd, dynamic=True)
GA_COMPILED = True
IDXCKPT = os.environ.get("P2_IDXCKPT", "0") == "1"   # checkpoint each indexer's score (8B at T=8192: its saved activations alone are ~36 GB)
CKPT = os.environ.get("P2_CKPT", "0") == "1"     # per-layer activation checkpointing (default OFF: 0.6B GSM 0.357->0.300 s/step, peak 8.8->11.7 GB, identical trajectory; set P2_CKPT=1 if 4B/8B run out of memory)
GA_TRITON = os.environ.get("GA_TRITON", "1") == "1"     # default ON (GSM8K 0.6B: 4000-step P2 50.3% vs 48.3% orig, 96:76 p=0.15; -20% phase-2 time). flash-style Triton kernels (rga2/ga_triton.py), keys == queries only


class GatedAttention(torch.autograd.Function):
    """Masked attention for one sequence. Forward = softmax over kept keys. Backward = usual dq/dk/dv for the kept
    pairs, and (if a buffer is given) adds G[t,s] summed over heads into `gbuf` [T, Tk] for ALL causal pairs.
    Keys may be [dense copy | sparse copy] (Tk = 2T, see finetune_rw). Chunked over queries; the per-chunk math is
    torch.compile'd (fuses the long elementwise chains) and uses the grouped GQA layout (no repeated K/V)."""

    @staticmethod
    def forward(ctx, q, k, v, keep, gbuf):
        _, H, T, D = q.shape; Hk = k.shape[1]; rep = H // Hk; scale = 1 / math.sqrt(D)
        ctx.tri = GA_TRITON and k.shape[2] == T
        if ctx.tri:
            from .ga_triton import ga_fwd
            qf, kf, vf = q[0].float().contiguous(), k[0].float().contiguous(), v[0].float().contiguous()
            o, lse = ga_fwd(qf, kf, vf, keep.contiguous(), scale)
            ctx.save_for_backward(q, k, v, keep, o, lse); ctx.gbuf = gbuf
            return o.to(q.dtype)[None]
        qg = q[0].float().view(Hk, rep, T, D); kf, vf = k[0].float(), v[0].float()
        o = torch.empty(Hk, rep, T, D, device=q.device); lse = torch.empty(Hk, rep, T, device=q.device)
        f = _ga_fwd_c if GA_COMPILED else _ga_fwd
        for c in range(0, T, CHUNK):
            o[:, :, c:c + CHUNK], lse[:, :, c:c + CHUNK] = f(qg[:, :, c:c + CHUNK], kf, vf, keep[c:c + CHUNK], scale)
        o = o.view(H, T, D).to(q.dtype)
        ctx.save_for_backward(q, k, v, keep, o, lse); ctx.gbuf = gbuf
        return o[None]

    @staticmethod
    def backward(ctx, dO):
        q, k, v, keep, o, lse = ctx.saved_tensors
        if ctx.tri:
            from .ga_triton import ga_bwd
            D = q.shape[-1]
            dq, dk, dv = ga_bwd(q[0].float().contiguous(), k[0].float().contiguous(), v[0].float().contiguous(), keep.contiguous(), o, lse,
                                dO[0].float().contiguous(), 1 / math.sqrt(D), ctx.gbuf)
            return dq[None].to(q.dtype), dk[None].to(k.dtype), dv[None].to(v.dtype), None, None
        _, H, T, D = q.shape; Hk, Tk = k.shape[1], k.shape[2]; rep = H // Hk; scale = 1 / math.sqrt(D)
        qg = q[0].float().view(Hk, rep, T, D); kf, vf = k[0].float(), v[0].float()
        dOg = dO[0].float().view(Hk, rep, T, D); og = o.float().view(Hk, rep, T, D)
        causal = torch.ones(T, T, dtype=torch.bool, device=q.device).tril()
        if Tk != T: causal = causal.repeat(1, Tk // T)
        dq = torch.empty(Hk, rep, T, D, device=q.device); dk = torch.zeros(Hk, Tk, D, device=q.device); dv = torch.zeros_like(dk)
        f = _ga_bwd_c if GA_COMPILED else _ga_bwd
        for c in range(0, T, CHUNK):
            sl = slice(c, c + CHUNK)
            dqc, dkc, dvc, g = f(qg[:, :, sl], kf, vf, dOg[:, :, sl], og[:, :, sl], lse[:, :, sl], keep[sl], causal[sl], scale)
            dq[:, :, sl] = dqc; dk += dkc; dv += dvc
            if ctx.gbuf is not None: ctx.gbuf[sl] += g
        return dq.view(H, T, D)[None].to(q.dtype), dk[None].to(k.dtype), dv[None].to(v.dtype), None, None


# ----------------------------------------------------------------------------------------------- sparse forward
class Trace:
    """One teacher-forced trace with its dense-teacher quantities (computed once)."""

    def __init__(self, lm, ids, P, W, L0, key_layer):
        self.ids, self.T, self.P, self.W = ids, len(ids), P, W
        self.key_layer = key_layer
        self.pos = torch.arange(self.T, device=ids.device)
        self.cos, self.sin = lm.rope(self.pos)
        x_final, hs = lm.dense_pass(ids, keep_layers={L0, key_layer})
        self.h_L0, self.r = hs[L0][None], hs[key_layer].float()             # input to the first sparse layer; deep key states
        with torch.no_grad():
            self.logp_full = torch.cat([F.log_softmax(lm.head(x_final[c:c + 512]), -1)
                                        for c in range(P, self.T - 1, 512)])  # rows P .. T-2 (predicting P+1 .. T-1)
        self.base, self.cand = base_and_candidates(self.T, P, W, ids.device)
        self.n_pred = self.T - 1 - P


def sparse_forward(lm, tr, L0, keeps=None, indexers=None, K=None, gbufs=None, select=None):
    """Run layers L0.. with a per-layer keep mask. Either `keeps` (list, one [T,T] mask per sparse layer) is given,
    or each layer's indexer selects its own top-K from the state entering that layer.
    gbufs: optional list of [T,T] buffers receiving each layer's gate gradient on backward.
    Returns final hidden [1,T,d], the keep masks used, and the indexer score matrices (if indexers)."""
    grad = gbufs is not None
    x = tr.h_L0 + (torch.zeros((), device=tr.h_L0.device, requires_grad=True) if grad else 0)
    used, scores = [], []
    tr.r_sparse = None
    for j, li in enumerate(range(L0, lm.n_layers)):
        if li == tr.key_layer: tr.r_sparse = x.detach()[0].float()          # deep state as the SPARSE model computes it
        if keeps is not None: keep = keeps[j]
        else:
            if IDXCKPT and torch.is_grad_enabled():   # keep only the indexer's inputs; its normed [T,d_model] activations are recomputed on backward
                s = checkpoint(indexers[j].score, tr.r, x.detach()[0].float(), tr.pos, use_reentrant=False)
            else: s = indexers[j].score(tr.r, x.detach()[0].float(), tr.pos)
            scores.append(s)
            keep = select(j, s.detach()) if select is not None else keep_from_order(tr.base, top_keys(s.detach(), tr.cand, K), K)   # select: dynamic budget (phase2 --dyn)
        used.append(keep)
        fn = lambda x_, li=li, keep=keep, gb=(gbufs[j] if grad else None): lm.post(li, x_, GatedAttention.apply(*lm.qkv(li, x_, tr.cos, tr.sin), keep, gb))
        x = checkpoint(fn, x, use_reentrant=False) if grad and CKPT else fn(x)
    return x, used, scores


def kl_sum(lm, x, tr, grad=True):
    """sum over generated positions of KL(p_full || p_sparse)."""
    tot = 0.
    for c in range(tr.P, tr.T - 1, 512):
        e = min(c + 512, tr.T - 1)
        f = lambda xc, lf: (lf.exp() * (lf - F.log_softmax(lm.head(xc)[0], -1))).sum()
        args_ = (x[:, c:e], tr.logp_full[c - tr.P:e - tr.P])
        tot = tot + (checkpoint(f, *args_, use_reentrant=False) if grad else f(*args_))
    return tot


def gate_gradients(lm, tr, L0, keeps):
    """one forward+backward at the given masks -> per-layer G [T,T] (list) and the KL per predicted token."""
    gbufs = [torch.zeros(tr.T, tr.T, device=tr.ids.device) for _ in keeps]
    x, _, _ = sparse_forward(lm, tr, L0, keeps=keeps, gbufs=gbufs)
    L = kl_sum(lm, x, tr); L.backward()
    return gbufs, L.item() / tr.n_pred


@torch.no_grad()
def eval_kl_sparse_r(lm, tr, L0, indexers, K, passes=2):
    """KL when the indexers' deep states r come from the sparse forward itself (as at decode time), approximated by
    re-running: pass 1 uses the dense r, each further pass uses the r the previous sparse pass produced.
    Prompt rows keep the dense r (the prompt is prefilled densely at decode time). Returns [KL after each pass]."""
    r_dense, out = tr.r, []
    for _ in range(passes):
        x, _, _ = sparse_forward(lm, tr, L0, indexers=indexers, K=K)
        out.append(float(kl_sum(lm, x, tr, grad=False)) / tr.n_pred)
        r_new = tr.r_sparse.clone(); r_new[:tr.P] = r_dense[:tr.P]; tr.r = r_new
    tr.r = r_dense
    return out


@torch.no_grad()
def eval_kl(lm, tr, L0, **kw):
    x, _, _ = sparse_forward(lm, tr, L0, **kw)
    return float(kl_sum(lm, x, tr, grad=False)) / tr.n_pred
