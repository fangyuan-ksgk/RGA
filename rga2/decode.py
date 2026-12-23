"""Batched greedy decoding with indexer-driven sparse attention, organised like DeepSeek-V3.2 DSA inference:

  1. indexer K cache: per sparse layer, one d-dim key per token (separate from the model's KV cache);
  2. indexer logits for the new query against that cache (DSA: DeepGEMM fp8_mqa_logits; same math here);
  3. row-wise top-k  -> token indices;
  4. token-level sparse attention over  sink + window + top-k  (DSA: FlashMLA sparse / FA3 with page size 1,
     i.e. the selected token indices act as a page table). Here: gather those KV rows, then attention.

Every shape is static (cache length Tmax, k, W, batch B), so one decode step can be captured in a CUDA graph and
replayed: this removes the per-op launch cost that dominates small-batch decoding of small models.
On Hopper/Blackwell, steps 2 and 4 map one-to-one onto DeepGEMM / FlashMLA-sparse (MLA) or FA3 paged (GQA) kernels;
on A100 (this machine) they run as plain torch ops inside the graph.

Semantics match sparse_decode.py: prompt prefilled densely (all but its last token); layers < L0 dense; in layers
>= L0 each generated query sees token 0, the last W tokens, and the top-k other keys by that layer's indexer."""
import math
import torch
import torch.nn.functional as F
from .indexer import load_indexers
SEL_SORT = __import__('os').environ.get('SEL_SORT', '1') == '1'   # k in (16, 256]: fused sort-based selection (rga2/topk_sort.py) instead of logits + torch.topk
KBIG_LAYERS = {int(x) for x in __import__('os').environ.get('KBIG_LAYERS', '').split(',') if x}   # per-layer budget: these layers use KBIG keys instead of k
KBIG = int(__import__('os').environ.get('KBIG', '0'))
DYN_PRICE = float(__import__('os').environ.get('DYN_PRICE', '0'))   # >0: dynamic budget (checkpoint from phase2 --dyn): keep every key whose calibrated value exceeds this price
DYN_CAP = int(__import__('os').environ.get('DYN_CAP', '256'))       # at most this many indexer-selected keys per query and layer
DYN_FLOOR = int(__import__('os').environ.get('DYN_FLOOR', '0'))     # dynamic budget: always keep at least this many top-scored keys per query and layer
DYN_LAYER_LOGP = [float(x) for x in __import__('os').environ.get('DYN_LAYER_LOGP', '').split(',') if x]   # dynamic budget: per sparse layer log-price (overrides DYN_PRICE / DYN_MID)
DYN_MID = float(__import__('os').environ.get('DYN_MID', '1'))       # dynamic budget: price multiplier in KBIG_LAYERS (diagnosis: <1 = more keys in the middle layers)
ORACLE_LAYERS = {int(x) for x in __import__('os').environ.get('ORACLE_LAYERS', '').split(',') if x}   # diagnosis only: these layers pick their k keys by the TRUE attention (summed over heads), not the indexer
DENSE_LAYERS = {int(x) for x in __import__('os').environ.get('DENSE_LAYERS', '').split(',') if x}   # diagnosis only: these layers attend densely
SEL_BASELINE = __import__('os').environ.get('SEL_BASELINE', '')   # '' (normal) | 'window' (control: sliding window of W+k, no indexer) | 'quest' (page min/max bounds, per layer, training-free)
from .topk_sort import indexer_select_auto
from .kernels import sparse_attn_decode, topk_chunked, dense_attn_decode, indexer_select, kv_write, chunk_attn, indexer_select_largek, sparse_attn_decode_tiled


def attend(q, K, V, ok):
    """single-token GQA attention without expanding KV: the H/Hk query heads that share a KV head become H/Hk
    "queries" of that head (flash-decoding layout), so SDPA can use its fused masked kernel.
    q [B, H, 1, D], K/V [B, Hk, S, D], ok [B, S] bool -> [B, H, 1, D]."""
    B, H, _, D = q.shape; Hk = K.shape[1]
    o = F.scaled_dot_product_attention(q.reshape(B, Hk, H // Hk, D), K, V, attn_mask=ok[:, None, None])
    return o.reshape(B, H, 1, D)


def _rms(x):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + torch.finfo(torch.float32).eps)



ORACLE_HEAD_LAYERS = {int(x) for x in __import__('os').environ.get('ORACLE_HEAD_LAYERS', '').split(',') if x}   # diagnosis only: each KV head keeps its OWN k keys (by true attention summed over its query group); same bytes read as one shared set of k


STRIDE_N = int(__import__('os').environ.get('STRIDE_N', '0'))   # diagnosis: of the k selected slots, the last STRIDE_N are evenly spaced positions over [1, pos-W] (selector picks only k-STRIDE_N)


def _stride_fill(sel, pos, k, W, n):
    """sel [B, 1+W+k] already holds sink, window and k-n selected rows in slots [1+W, 1+W+k-n); fill the last n slots with
    evenly spaced rows of [1, pos-W], -1 for duplicates of selected rows / of each other."""
    hi = (pos - W).clamp(min=0).float()                                     # candidates 1..hi
    j = torch.arange(n, device=pos.device).float()
    st = (1 + ((j[None] + 0.5) * hi[:, None] / n).floor()).long()           # [B, n]
    ok = st <= hi[:, None].long()
    ok[:, 1:] &= st[:, 1:] != st[:, :-1]
    got = sel[:, 1 + W:1 + W + k - n].long()
    ok &= ~(st[:, :, None] == got[:, None, :]).any(-1)
    sel[:, 1 + W + k - n:1 + W + k] = torch.where(ok, st, -1).to(torch.int32)


def _oracle_head_attn(q, K, V, pos, k, W):
    """diagnosis: attention over sink + window + top-k keys chosen separately per KV head (torch, not fast). -> [B, H, D] bf16"""
    B, H, D = q.shape; Hk, T = K.shape[1], K.shape[2]; G = H // Hk
    s = torch.einsum("bkgd,bktd->bkgt", q.view(B, Hk, G, D), K[:B]).float() / math.sqrt(D)
    t = torch.arange(T, device=q.device)
    s = s.masked_fill((t[None] > pos[:, None])[:, None, None], -float("inf"))
    ps = torch.softmax(s, -1).sum(2)                                        # [B, Hk, T]
    cand = (t[None] > 0) & (t[None] <= (pos - W)[:, None])                  # [B, T]
    v, i = torch.topk(ps.masked_fill(~cand[:, None], -float("inf")), k, -1)  # [B, Hk, k]
    keep = (t[None] == 0) | ((t[None] <= pos[:, None]) & (t[None] > (pos - W)[:, None]))
    keep = keep[:, None].expand(B, Hk, T).clone()
    keep.scatter_(-1, i, torch.isfinite(v) | keep.gather(-1, i))
    p = torch.softmax(s.masked_fill(~keep[:, :, None], -float("inf")), -1)
    o = torch.einsum("bkgt,bktd->bkgd", p, V[:B].float())
    return o.reshape(B, H, D).to(q.dtype)


ORACLE_SCORE = __import__('os').environ.get('ORACLE_SCORE', 'p')   # diagnosis: 'p' = attention prob, 'pv' = prob x |v|
VN_ = [None]                                                             # value cache of the current layer, set by the caller for ORACLE_SCORE=pv


def _oracle_sel(q, K, pos, k, W, sel):
    """diagnosis: sel[b] = [sink 0, window, top-k rows by full-attention probability summed over all heads] (-1 = skip)."""
    B, H, D = q.shape; Hk, T = K.shape[1], K.shape[2]; G = H // Hk
    s = torch.einsum("bkgd,bktd->bkgt", q.view(B, Hk, G, D), K[:B]).float() / math.sqrt(D)
    t = torch.arange(T, device=q.device)
    s = s.masked_fill((t[None] > pos[:, None])[:, None, None], -float("inf"))
    pr = torch.softmax(s, -1)                                               # [B, Hk, G, T]
    if ORACLE_SCORE == "pv":                                                # output-aware: attention prob x |value| of that KV head
        pr = pr * VN_[0][:B].float().norm(dim=-1)[:, :, None, :]
    ps = pr.sum((1, 2))                                                     # [B, T]
    cand = (t[None] > 0) & (t[None] <= (pos - W)[:, None])
    v, i = torch.topk(ps.masked_fill(~cand, -float("inf")), k, -1)
    win = pos[:, None] - torch.arange(W, device=q.device)[None]
    sel[:, 0] = 0
    sel[:, 1:1 + W] = torch.where(win > 0, win, -1).to(torch.int32)
    sel[:, 1 + W:1 + W + k] = torch.where(torch.isfinite(v), i, -1).to(torch.int32)
    return sel

QUEST_PAGE = int(__import__('os').environ.get('QUEST_PAGE', '16'))


def _quest_sel(q, K, pos, k, W, sel):
    """baseline (Quest, Tang et al. 2024, training-free): keys in pages of QUEST_PAGE tokens; page score = upper bound of
    q.k over the page from per-channel key min/max, summed over all query heads (one selection per layer, shared by its
    heads, same as the indexer rows); the k/QUEST_PAGE best pages that lie before the window are attended."""
    B, H, D = q.shape; Hk, T = K.shape[1], K.shape[2]; G = H // Hk; P = QUEST_PAGE; NP = T // P; npg = k // P
    Kp = K[:B, :, :NP * P].view(B, Hk, NP, P, D)
    t = torch.arange(NP * P, device=q.device).view(NP, P)
    valid = (t[None] <= (pos - W)[:, None, None])                            # [B, NP, P] token is before the window
    big = torch.finfo(torch.float32).max
    # bounds of every page without a mask (bf16 reduction, exact), then the one page that straddles pos-W is redone with its mask
    kmax = Kp.amax(3).float(); kmin = Kp.amin(3).float()                     # [B, Hk, NP, D]
    bp = ((pos - W).clamp(min=0) // P).clamp(max=NP - 1)                       # [B] boundary page
    ar = torch.arange(B, device=q.device)
    pg = Kp[ar, :, bp].float()                                               # [B, Hk, P, D]
    mb = valid[ar, bp][:, None, :, None]                                     # [B, 1, P, 1]
    kmax[ar, :, bp] = pg.masked_fill(~mb, -big).amax(2); kmin[ar, :, bp] = pg.masked_fill(~mb, big).amin(2)
    qf = q.view(B, Hk, G, D).float()
    sc = torch.maximum(qf[:, :, :, None] * kmax[:, :, None], qf[:, :, :, None] * kmin[:, :, None]).sum(-1).sum((1, 2))   # [B, NP]
    sc = sc.masked_fill(~valid.any(-1), -float("inf"))
    v, pi = torch.topk(sc, npg, -1)                                          # [B, npg]
    tok = pi[:, :, None] * P + torch.arange(P, device=q.device)[None, None]   # [B, npg, P]
    ok = torch.isfinite(v)[:, :, None] & (tok > 0) & (tok <= (pos - W)[:, None, None])
    win = pos[:, None] - torch.arange(W, device=q.device)[None]
    sel[:, 0] = 0
    sel[:, 1:1 + W] = torch.where(win > 0, win, -1).to(torch.int32)
    sel[:, 1 + W:1 + W + npg * P] = torch.where(ok, tok, -1).reshape(B, -1).to(torch.int32)
    sel[:, 1 + W + npg * P:] = -1
    return sel


def cut_logits(s, ok, K, a, shift):
    """s [N, C] scores of the listed keys, ok [N, C] valid, K = reference budget. Keep logit = exp(a) * (s - s_ref) / sd - shift, where
    s_ref = midpoint of the row's K-th and (K+1)-th best score (a row with at most K keys keeps them all) and sd = the row's score spread.
    shift = 0 reproduces the fixed top-K budget exactly. s_ref and sd are part of the policy, so gradients flow through them."""
    v = torch.sort(s.masked_fill(~ok, -float("inf")), -1, descending=True).values; n = ok.sum(-1, keepdim=True)
    v = torch.where(torch.isfinite(v), v, torch.zeros_like(v))               # padding never enters ref (chosen by n), keep it finite
    z = s.masked_fill(~ok, 0.); mu = z.sum(-1, keepdim=True) / n.clamp_min(1)
    sd = (((z - mu) ** 2 * ok).sum(-1, keepdim=True) / n.clamp_min(1) + 1e-8).sqrt()
    few = v.gather(-1, (n - 1).clamp_min(0)) - sd
    ref = torch.where(n > K, (v[:, K - 1:K] + v[:, K:K + 1]) / 2, few)
    return a.exp() * (s - ref) / sd - shift[:, None]


class IndexerBank:
    """All sparse layers' indexers as a few bf16 matrices. Each RMSNorm weight is folded into the projection after it
    (rms(x)*g @ W^T = rms(x) @ (W*g)^T), so:
      - the previous-token part of every layer's query and head weights = ONE matmul per step (same input r_prev),
      - every layer's deep key part = ONE matmul at the key layer (same input r_new),
      - the per-layer part (current state x: query, head weights, k_mix key) = one matmul per layer."""

    def __init__(self, nets):
        n0 = nets[0]; self.H, self.d, self.nS, self.k_mix = n0.nh, n0.d, len(nets), n0.cfg["k_mix"]
        self.rope = n0.rope; s = 1 / math.sqrt(self.H)
        fold = lambda lin, norm, c=1.0: lin.weight * norm.weight[None] * c
        bf = lambda t: t.to(torch.bfloat16).contiguous()
        self.Wr = bf(torch.cat([torch.cat([fold(n.wq, n.norm), fold(n.ww, n.norm, s)]) for n in nets]))
        self.Wk = bf(torch.cat([fold(n.wk, n.knorm) for n in nets]))
        self.Wx = bf(torch.stack([torch.cat([fold(n.wq2, n.norm2), fold(n.ww2, n.norm2, s)]
                                            + ([fold(n.wk2, n.knorm2)] if self.k_mix else [])) for n in nets]))
        self.inv_sqrt_d = 1 / math.sqrt(self.d)
        H, d, Hd = self.H, self.d, self.H * self.d
        def prep(qr_j, xi, Wx_j, pos):                      # per-layer query / head weights / k_mix key; xi = plain-RMS'd x, bf16
            px = xi @ Wx_j.T
            qi = self.rope((qr_j[:, :Hd] + px[:, :Hd]).float().view(-1, H, d), pos).to(torch.bfloat16)
            return qi, (qr_j[:, Hd:] + px[:, Hd:Hd + H]).float(), px[:, Hd + H:].float()
        self.prep = torch.compile(prep, dynamic=False, fullgraph=True)


class Decoder:
    def __init__(self, lm, ckpt=None, k=8, W=64, B=1, Tmax=4096, graph=True, ik_dtype=torch.float32, lag_all=True, fast=False):
        self.fast = fast            # bf16 folded indexer bank (IndexerBank) instead of per-layer fp32 modules
        self.lag_all = lag_all   # False reproduces sparse_decode.py: layers after key_layer used the CURRENT token's deep state
        self.lm, self.k, self.W, self.B, self.Tmax, self.use_graph = lm, k, W, B, Tmax, graph
        dev = "cuda"
        self.sparse = ckpt is not None
        if self.sparse:
            layers, self.nets = load_indexers(ckpt)
            self.L0 = layers[0]
            self.shared = len(layers) == 1                     # ONE indexer: mask computed at layer L0, reused by every sparse layer
            assert self.shared or layers == list(range(self.L0, lm.n_layers))
            assert not self.shared or fast, "shared-mask decoding is implemented in the fast path only"
            self.key_layer = self.nets[0].cfg["key_layer"]; self.k_mix = self.nets[0].cfg["k_mix"]
            d = self.nets[0].d
            if fast:
                self.bank = IndexerBank(self.nets); ik_dtype = torch.bfloat16
                self.sel = torch.zeros(B, 1 + W + k, dtype=torch.int32, device=dev)          # attention index list (-1 = skip)
                if KBIG_LAYERS and KBIG: self.sel_big = torch.zeros(B, 1 + W + KBIG, dtype=torch.int32, device=dev)
                if DYN_PRICE > 0:
                    cal = torch.load(ckpt, weights_only=False, map_location="cpu").get("calib")
                    assert cal is not None, "DYN_PRICE needs a checkpoint trained with phase2 --dyn"
                    self.calib = torch.tensor(cal, device=dev); self.log_price = math.log(DYN_PRICE)
                    cut = torch.load(ckpt, weights_only=False, map_location="cpu").get("cut")   # rga2/grpo.py: the indexer's own per-query cut-off
                    self.cut = {k_: v_.to(dev).float() for k_, v_ in cut.items() if k_ != "K"} if cut is not None else None
                    self.cut_K = [int(v_) for v_ in cut["K"]] if cut is not None else None
                    self.cut_noise = torch.zeros(len(self.nets), B, DYN_CAP, device=dev)       # logistic noise while sampling (GRPO); 0 = deterministic
                    self.sel_now = torch.full((len(self.nets), B, DYN_CAP), -1, dtype=torch.int16, device=dev)
                    self.sel_dyn = torch.zeros(B, 1 + W + DYN_CAP, dtype=torch.int32, device=dev)
                    self.dyn_cnt = torch.zeros(B, len(self.nets), device=dev)       # selected keys summed over active steps, per row and layer
                    self.dyn_active = torch.ones(B, device=dev); self.dyn_tok = torch.zeros(B, device=dev)
            self.IK = torch.zeros(len(self.nets), B, Tmax, d, device=dev, dtype=ik_dtype)   # indexer key cache
            self.kacc = torch.zeros(len(self.nets), B, d, device=dev)                         # current token's keys (pre-RoPE)
            self.r_prev = torch.zeros(B, lm.d_model, device=dev)                              # previous token's deep state
        nL = lm.n_layers
        self.K = torch.zeros(nL, B, lm.Hk, Tmax, lm.D, device=dev, dtype=torch.bfloat16)
        self.V = torch.zeros_like(self.K)
        self.pos = torch.zeros(B, dtype=torch.long, device=dev)                               # position being written
        self.cur = torch.zeros(B, dtype=torch.long, device=dev)                               # token being fed
        self.nxt = torch.zeros(B, dtype=torch.long, device=dev)
        self.bidx = torch.arange(B, device=dev)
        self.graph = None; self._dense_now = False; self._part = "all"; self.split_what = "all"

    # ------------------------------------------------------------------------------------------- prefill
    @torch.no_grad()
    def prefill(self, b, ids):
        """dense prefill of ids[:-1] into slot b; ids[-1] becomes the first token fed to step()."""
        lm, P = self.lm, len(ids) - 1
        fused, lm.fused = getattr(lm, "fused", None), None       # prefill: plain HF modules (compiled ops are shape-specialised)
        try: self._prefill(b, ids, lm, P)
        finally: lm.fused = fused

    def _prefill(self, b, ids, lm, P):
        pos = torch.arange(P, device="cuda"); cos, sin = lm.rope(pos)
        x = lm.embed(ids[None, :P]); hs = {}
        for li in range(lm.n_layers):
            hs[li] = x[0].float()
            q, k, v = lm.qkv(li, x, cos, sin)
            self.K[li, b, :, :P], self.V[li, b, :, :P] = k[0], v[0]
            x = lm.post(li, x, F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True))
        if self.sparse:
            r = hs[self.key_layer]
            for j, net in enumerate(self.nets):
                self.IK[j, b, :P] = self._ikq(net.key(r, hs[self.L0 + j], pos))
            self.r_prev[b] = r[-1]
        self.pos[b], self.cur[b] = P, ids[-1]

    def _ikq(self, x):
        """indexer keys -> cache dtype. ik_fp8=True simulates DeepGEMM's fp8 indexer cache (e4m3, one scale per key)."""
        if getattr(self, "ik_fp8", False):
            sc = x.float().abs().amax(-1, keepdim=True).clamp_min(1e-8) / 448.
            x = (x.float() / sc).to(torch.float8_e4m3fn).float() * sc
        return x.to(self.IK.dtype)

    # split-step diagnostic: which stored state the dense pass ("state") provides instead of the sparse one ("out").
    # split_what: "all" | "kv" (model K/V only) | "ik" (indexer keys + deep state only)
    def _kv_here(self):
        if self._part == "all": return True
        if self._part == "out": return True                                 # own k/v needed for this step's attention
        return self.split_what in ("all", "kv")

    def _ik_here(self):
        if self._part == "all": return True
        dense_does = self.split_what in ("all", "ik")
        return dense_does if self._part == "state" else not dense_does

    @torch.no_grad()
    def rewrite(self, b, ids, p0):
        """re-encode cache rows p0 .. p0+n-1 of slot b DENSELY (tokens ids, already generated): model K/V, indexer keys
        and the last deep state are overwritten with what the full model computes. Like a prefill of a chunk on top of
        the existing cache (FlashAttention-style chunked prefill)."""
        lm, n = self.lm, len(ids)
        fused, lm.fused = getattr(lm, "fused", None), None
        try:
            pos = torch.arange(p0, p0 + n, device="cuda"); cos, sin = lm.rope(pos)
            allowed = torch.arange(p0 + n, device="cuda")[None] <= pos[:, None]          # [n, p0+n] causal with offset
            x = lm.embed(ids[None]); hs = {}
            for li in range(lm.n_layers):
                hs[li] = x[0].float()
                q, k, v = lm.qkv(li, x, cos, sin)
                self.K[li, b, :, p0:p0 + n], self.V[li, b, :, p0:p0 + n] = k[0], v[0]
                o = F.scaled_dot_product_attention(q, self.K[li, b:b + 1, :, :p0 + n], self.V[li, b:b + 1, :, :p0 + n],
                                                   attn_mask=allowed[None, None], enable_gqa=True)
                x = lm.post(li, x, o)
            if self.sparse:
                r = hs[self.key_layer]
                for j, net in enumerate(self.nets):
                    self.IK[j, b, p0:p0 + n] = net.key(r, hs[self.L0 + j], pos).to(self.IK.dtype)
                self.r_prev[b] = r[-1]
        finally:
            lm.fused = fused

    @torch.no_grad()
    def rewrite_all(self, ids, p0):
        """batched rewrite(): ids [B, n] tokens at positions p0[b] .. p0[b]+n-1 (p0 [B] long). One masked attention over
        the whole cache per layer; rows' positions differ, so RoPE and cache writes use per-row positions."""
        lm, (B, n) = self.lm, ids.shape
        fused, lm.fused = getattr(lm, "fused", None), None
        try:
            pos = p0[:, None] + torch.arange(n, device="cuda")[None]                     # [B, n]
            cos, sin = lm.rope(pos)                                                       # [B, n, D]
            allowed = torch.arange(self.Tmax, device="cuda")[None, None] <= pos[:, :, None]   # [B, n, Tmax]
            bi = self.bidx[:, None].expand(B, n)
            x = lm.embed(ids); hs = {}
            for li in range(lm.n_layers):
                hs[li] = x.float()
                q, k, v = lm.qkv(li, x, cos, sin)                                         # [B, H(k), n, D]
                self.K[li][bi, :, pos] = k.transpose(1, 2); self.V[li][bi, :, pos] = v.transpose(1, 2)
                o = F.scaled_dot_product_attention(q, self.K[li], self.V[li], attn_mask=allowed[:, None], enable_gqa=True)
                x = lm.post(li, x, o)
            if self.sparse:
                r = hs[self.key_layer]
                for j, net in enumerate(self.nets):
                    self.IK[j][bi, pos] = net.key(r.reshape(B * n, -1), hs[self.L0 + j].reshape(B * n, -1), pos.reshape(-1)).view(B, n, -1).to(self.IK.dtype)
                self.r_prev.copy_(r[:, -1])
        finally:
            lm.fused = fused

    def _rewrite_fast(self):
        """fast rewrite_all(): the n chunk tokens of every row become B*n independent "decode rows" (all per-token
        ops batch into matmuls with M = B*n); attention reads the shared cache row via a row map, with per-token
        length (causal inside the chunk: each layer writes all chunk K/V before attending). Reads self.rw_ids [B, n]."""
        lm, (B, n) = self.lm, self.rw_ids.shape; Bv = B * n
        row = self.bidx.to(torch.int32).repeat_interleave(n)                              # [Bv]
        pos = ((self.pos - n)[:, None] + torch.arange(n, device="cuda")[None]).reshape(Bv)
        length = (pos + 1).to(torch.int32)
        cos, sin = lm.rope(pos[:, None]); cos, sin = cos[:, None], sin[:, None]
        x = lm.embed(self.rw_ids.reshape(Bv, 1))
        _, h, xi = lm._tail(x, torch.zeros_like(x), lm.layers[0].input_layernorm.weight)
        if self.sparse:
            bk = self.bank; Hd = bk.H * bk.d; kacc = torch.zeros(bk.nS, Bv, bk.d, device="cuda")
        for li in range(lm.n_layers):
            layer = lm.layers[li]; a = layer.self_attn
            Wqkv, Wgu, nq, nk, ng = lm.fused[li]
            q, k, v = lm._qk(h @ Wqkv.T, nq, nk, a.q_norm.weight, a.k_norm.weight, cos, sin)
            kv_write(k[:, :, 0], v[:, :, 0], self.K[li], self.V[li], pos, row)
            qc = q[:, :, 0].view(B, n, -1, q.shape[-1]).transpose(1, 2)                  # [B, H, n, D]
            o = chunk_attn(qc, self.K[li], self.V[li], self.pos - n).transpose(1, 2).reshape(Bv, -1, q.shape[-1])
            if self.sparse and li >= self.L0 and bk.k_mix:
                kacc[li - self.L0] += (xi[:, 0] @ bk.Wx[li - self.L0][Hd + bk.H:].T).float()
            if self.sparse and li == self.key_layer:
                self.r_prev.copy_(x[:, 0].view(B, n, -1)[:, -1])
                kacc += (xi[:, 0] @ bk.Wk.T).float().view(Bv, bk.nS, bk.d).transpose(0, 1)
            x, h2 = lm._add_rms(x, a.o_proj(o.reshape(Bv, 1, -1)), layer.post_attention_layernorm.weight)
            wn = lm.layers[li + 1].input_layernorm.weight if li + 1 < lm.n_layers else lm.hf.model.norm.weight
            x, h, xi = lm._tail(x, layer.mlp.down_proj(lm._silu_mul(h2 @ Wgu.T, ng)), wn)
        if self.sparse:
            ik = bk.rope(kacc.transpose(0, 1), pos).transpose(0, 1).to(self.IK.dtype)      # [nS, Bv, d]
            self.IK[:, row.long(), pos] = self._ikq(ik)

    @torch.no_grad()
    def rewrite_fast(self, ids):
        """ids [B, n]: the last n processed tokens of every row. CUDA-graph captured per n."""
        n = ids.shape[1]
        if not hasattr(self, "rw_ids") or self.rw_ids.shape[1] != n:
            self.rw_ids = torch.zeros(self.B, n, dtype=torch.long, device="cuda")
        self.rw_ids.copy_(ids)
        if not self.use_graph: return self._rewrite_fast()
        graphs = self.__dict__.setdefault("graphs", {})
        key = ("rw", n)
        if key not in graphs:
            snap = [t.clone() for t in self._state()]
            s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2): self._rewrite_fast()
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g): self._rewrite_fast()
            for t, v in zip(self._state(), snap): t.copy_(v)
            del snap; graphs[key] = g
        graphs[key].replay()

    # ------------------------------------------------------------------------------------------- one step
    def _step(self):
        lm, B, W, T = self.lm, self.B, self.W, self.Tmax
        pos, b = self.pos, self.bidx
        cos, sin = lm.rope(pos[:, None])                                     # [B, 1, D]
        x = lm.embed(self.cur[:, None])                                      # [B, 1, d_model]
        ar = torch.arange(T, device="cuda")
        valid = ar[None] <= pos[:, None]                                     # dense rows: causal over the cache
        length = (pos + 1).to(torch.int32)
        if self.sparse:
            cand = (ar[None] > 0) & (ar[None] <= pos[:, None] - W)           # selectable: not sink, not window
            win = pos[:, None] - torch.arange(W, device="cuda")              # window positions, newest first
            sel_base = torch.cat([torch.zeros(B, 1, dtype=torch.long, device="cuda"), win.clamp_min(0)], 1)
            ok_base = torch.cat([torch.ones(B, 1, dtype=torch.bool, device="cuda"), win > 0], 1)
            r_new = None
            if self.fast:
                bk = self.bank; Hd = bk.H * bk.d
                qr = (_rms(self.r_prev).to(torch.bfloat16) @ bk.Wr.T).view(B, bk.nS, Hd + bk.H)
        for li in range(lm.n_layers):
            q, k, v = lm.qkv(li, x, cos, sin)
            self.K[li, b, :, pos], self.V[li, b, :, pos] = k[:, :, 0], v[:, :, 0]
            if not self.sparse or li < self.L0:
                o = (dense_attn_decode(q[:, :, 0], self.K[li], self.V[li], length)[:, :, None] if self.fast
                     else attend(q, self.K[li], self.V[li], valid))
            elif self.fast:
                j = li - self.L0
                qi, w, kx = bk.prep(qr[:, j], _rms(x[:, 0]).to(torch.bfloat16), bk.Wx[j], pos)
                indexer_select(qi, w, self.IK[j], pos, self.k, W, bk.inv_sqrt_d, self.sel)
                o = sparse_attn_decode(q[:, :, 0], self.K[li], self.V[li], self.sel)[:, :, None]
                if bk.k_mix and self._part != "out": self.kacc[j] += kx
            else:
                j, net = li - self.L0, self.nets[li - self.L0]; xf = x[:, 0].float()
                rq = r_new if (not self.lag_all and li > self.key_layer) else self.r_prev
                qi, w = net.query(rq, xf, pos)                      # [B, H, d], [B, H]
                dots = torch.einsum("bhd,btd->bht", qi.to(self.IK.dtype), self.IK[j]).float() / math.sqrt(net.d)
                logit = torch.einsum("bh,bht->bt", w, torch.relu(dots)).masked_fill(~cand, -float("inf"))
                tv, ti = torch.topk(logit, self.k, -1)
                sel = torch.cat([sel_base, ti], 1); ok = torch.cat([ok_base, torch.isfinite(tv)], 1)   # [B, 1+W+k]
                Ks = self.K[li][b[:, None], :, sel].transpose(1, 2)          # [B, Hk, S, D]: page-size-1 gather
                Vs = self.V[li][b[:, None], :, sel].transpose(1, 2)
                o = attend(q, Ks, Vs, ok)
                if self.k_mix: self.kacc[j] += net.wk2(net.knorm2(xf))
            if self.sparse and li == self.key_layer:
                r_new = x[:, 0].float()
                if self.fast: self.kacc += (_rms(r_new).to(torch.bfloat16) @ bk.Wk.T).float().view(B, bk.nS, bk.d).transpose(0, 1)
                else:
                    for jj, n in enumerate(self.nets): self.kacc[jj] += n.wk(n.knorm(r_new))
            x = lm.post(li, x, o)
        if self.sparse and self.fast:                                        # all layers' keys of this token at once
            self.IK[:, b, pos] = bk.rope(self.kacc.transpose(0, 1), pos).transpose(0, 1).to(self.IK.dtype)
        elif self.sparse:
            for j, net in enumerate(self.nets):                              # this token's indexer keys, for later queries
                self.IK[j, b, pos] = net.rope(self.kacc[j], pos).to(self.IK.dtype)
        if self.sparse:
            self.kacc.zero_(); self.r_prev.copy_(r_new)
        self.nxt.copy_(lm.head(x[:, 0]).argmax(-1))
        self.pos += 1; self.cur.copy_(self.nxt)


    def _cut_mask(self, j, qi, w, sl, xj):
        """keep key s for query t iff its cut_logits > noise (0 at evaluation); shift = wr_j.rms(r_prev) + wx_j.rms(x) + b_j."""
        W = self.W; idx = sl[:, 1 + W:].clone(); ok = idx >= 0; c = self.cut   # clone: sl is overwritten below, the record needs the offered list
        kg = self.IK[j][self.bidx[:, None], idx.clamp_min(0).long()]
        dots = torch.einsum("bhd,bkd->bhk", qi.float(), kg.float()) * self.bank.inv_sqrt_d
        s = torch.einsum("bh,bhk->bk", w.float(), torch.relu(dots))
        u = cut_logits(s, ok, self.cut_K[j], c["a"][j], self._cut_r[:, j] + xj.float() @ c["wx"][j] + c["b"][j])
        keep = ok & (u > self.cut_noise[j])
        sl[:, 1 + W:] = torch.where(keep, idx, torch.full_like(idx, -1))
        self.sel_now[j].copy_(torch.where(keep, idx, torch.where(ok, -idx - 2, torch.full_like(idx, -1))))   # kept s -> s, offered but dropped s -> -s-2, empty -> -1
        self.dyn_cnt[:, j] += keep.sum(-1).float() * self.dyn_active

    def _dyn_mask(self, j, qi, w, sl):
        """dynamic budget: of the top-DYN_CAP keys, keep those whose calibrated value exp(a)*score+b exceeds log(price); -1 the rest."""
        W = self.W; idx = sl[:, 1 + W:]; ok = idx >= 0
        kg = self.IK[j][self.bidx[:, None], idx.clamp_min(0).long()]                       # [B, cap, d]
        dots = torch.einsum("bhd,bkd->bhk", qi.float(), kg.float()) * self.bank.inv_sqrt_d
        u = self.calib[j, 0].exp() * torch.einsum("bh,bhk->bk", w.float(), torch.relu(dots)) + self.calib[j, 1]
        lp = DYN_LAYER_LOGP[j] if DYN_LAYER_LOGP else self.log_price + (math.log(DYN_MID) if (j + self.L0) in KBIG_LAYERS else 0.)
        keep = ok & (u > lp)
        if DYN_FLOOR > 0:
            top = torch.topk(u.masked_fill(~ok, -float("inf")), DYN_FLOOR, -1).indices
            keep = keep | (ok & torch.zeros_like(ok).scatter_(-1, top, True))
        sl[:, 1 + W:] = torch.where(keep, idx, torch.full_like(idx, -1))
        self.dyn_cnt[:, j] += keep.sum(-1).float() * self.dyn_active

    def _step_fast(self):
        """same math as _step(fast=True) with fewer launches: residual add + next norms fused (lm._tail), q/k norm +
        RoPE fused (lm._qk), one K/V cache write kernel, fused indexer + top-k."""
        lm, W, pos = self.lm, self.W, self.pos
        cos, sin = lm.rope(pos[:, None]); cos, sin = cos[:, None], sin[:, None]          # [B, 1, 1, D]
        length = (pos + 1).to(torch.int32)
        x = lm.embed(self.cur[:, None])
        _, h, xi = lm._tail(x, torch.zeros_like(x), lm.layers[0].input_layernorm.weight)
        if self.sparse:
            bk = self.bank; Hd = bk.H * bk.d
            qr = (_rms(self.r_prev).to(torch.bfloat16) @ bk.Wr.T).view(self.B, bk.nS, Hd + bk.H)
            if DYN_PRICE > 0 and self.cut is not None: self._cut_r = _rms(self.r_prev) @ self.cut["wr"].T   # [B, nS]
        for li in range(lm.n_layers):
            layer = lm.layers[li]; a = layer.self_attn
            Wqkv, Wgu, nq, nk, ng = lm.fused[li]
            q, k, v = lm._qk(h @ Wqkv.T, nq, nk, a.q_norm.weight, a.k_norm.weight, cos, sin)
            if self._kv_here(): kv_write(k[:, :, 0], v[:, :, 0], self.K[li], self.V[li], pos)
            if not self.sparse or li < self.L0:
                o = dense_attn_decode(q[:, :, 0], self.K[li], self.V[li], length)
            else:
                j = 0 if self.shared else li - self.L0
                fresh = not self.shared or li == self.L0                  # shared mode: select once (at L0), reuse below
                if fresh: qi, w, kx = bk.prep(qr[:, j], xi[:, 0], bk.Wx[j], pos)
                if self._dense_now or li in DENSE_LAYERS: o = dense_attn_decode(q[:, :, 0], self.K[li], self.V[li], length)   # refresh step
                else:
                    big = li in KBIG_LAYERS and KBIG > 0; kl = KBIG if big else self.k; sl = self.sel_big if big else self.sel
                    if DYN_PRICE > 0: kl, sl = DYN_CAP, self.sel_dyn
                    sel_fn = indexer_select if kl <= 16 else (indexer_select_auto if SEL_SORT else indexer_select_largek)   # fused k-way max for small k, bitonic-sort select for medium k, radix top-k beyond
                    ks = kl - STRIDE_N if STRIDE_N else kl; sv = sl[:, :1 + W + ks]
                    if li in ORACLE_LAYERS: VN_[0] = self.V[li]; _oracle_sel(q[:, :, 0], self.K[li], pos, ks, W, sv)
                    elif fresh: (sel_fn if ks > 16 or not STRIDE_N else indexer_select)(qi, w, self.IK[j], pos, ks, W, bk.inv_sqrt_d, sv)
                    if DYN_PRICE > 0 and fresh: self._dyn_mask(j, qi, w, sl) if self.cut is None else self._cut_mask(j, qi, w, sl, xi[:, 0])
                    if STRIDE_N and (fresh or li in ORACLE_LAYERS): _stride_fill(sl, pos, kl, W, STRIDE_N)
                    if SEL_BASELINE == "quest": _quest_sel(q[:, :, 0], self.K[li], pos, kl, W, sl)
                    if fresh and SEL_BASELINE == "window":   # control: ignore the indexer, top-k slots = the k tokens just before the window
                        wp = pos[:, None] - W - torch.arange(kl, device=pos.device)[None]   # agy fix: kl/sl (was self.k/self.sel, so
                        sl[:, 1 + W:1 + W + kl] = torch.where(wp > 0, wp, -1).to(torch.int32)  # KBIG layers kept the indexer's picks)
                    o = _oracle_head_attn(q[:, :, 0], self.K[li], self.V[li], pos, kl, W) if li in ORACLE_HEAD_LAYERS else sparse_attn_decode_tiled(q[:, :, 0], self.K[li], self.V[li], sl)
                if bk.k_mix and self._ik_here() and fresh: self.kacc[j] += kx
            if self.sparse and li == self.key_layer and self._ik_here():
                self.r_prev.copy_(x[:, 0])                                  # read by the NEXT step only (qr above is done)
                self.kacc += (xi[:, 0] @ bk.Wk.T).float().view(self.B, bk.nS, bk.d).transpose(0, 1)
            x, h2 = lm._add_rms(x, a.o_proj(o.reshape(self.B, 1, -1)), layer.post_attention_layernorm.weight)
            wn = lm.layers[li + 1].input_layernorm.weight if li + 1 < lm.n_layers else lm.hf.model.norm.weight
            x, h, xi = lm._tail(x, layer.mlp.down_proj(lm._silu_mul(h2 @ Wgu.T, ng)), wn)
        if self.sparse and self._ik_here():
            self.IK[:, self.bidx, pos] = self._ikq(bk.rope(self.kacc.transpose(0, 1), pos).transpose(0, 1))
            self.kacc.zero_()
        if self._part == "state":                                            # split step, pass 2: cache/state only
            self.pos += 1; self.cur.copy_(self.nxt); return
        lg = self.lm.hf.lm_head(h[:, 0])
        if getattr(self, "logit_bias", None) is not None: lg = lg + self.logit_bias                      # control experiment only
        if getattr(self, "logit_noise", 0): lg = lg.float() + self.logit_noise * torch.randn(lg.shape, device=lg.device)   # control experiment only
        if getattr(self, "keep_logits", False): self.last_logits = lg.float()
        self.nxt.copy_(lg.argmax(-1))
        if self._part == "out": return                                       # split step, pass 1: output only
        self.pos += 1; self.cur.copy_(self.nxt)

    @torch.no_grad()
    def step(self, dense=False):
        """dense=True (sparse decoders only): this step attends densely in every layer (a "refresh" step); the
        indexer keys are still computed and cached. Each mode gets its own CUDA graph."""
        f = self._step_fast if self.fast else self._step
        self._dense_now = dense
        if dense == "split":
            # diagnostic: the SPARSE forward picks the token (its own K/V at pos used only for this step), then a DENSE
            # forward of the same token overwrites everything stored for later steps (K/V, indexer keys, deep state)
            def f():
                self._part, self._dense_now = "out", False; self._step_fast()
                self._part, self._dense_now = "state", True; self._step_fast()
                self._part, self._dense_now = "all", False
        if not self.use_graph: return f()
        graphs = self.__dict__.setdefault("graphs", {})
        if dense not in graphs:                                              # warm up on a side stream, then capture
            snap = [t.clone() for t in self._state()]
            s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2): f()
            torch.cuda.current_stream().wait_stream(s)
            for t, v in zip(self._state(), snap): t.copy_(v)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g): f()
            for t, v in zip(self._state(), snap): t.copy_(v)                 # capture also ran the step once
            del snap; graphs[dense] = g
        graphs[dense].replay()

    def _state(self):
        """small state a warm-up/capture step changes. Its cache writes land at positions pos and pos+1, which the
        real steps overwrite, so the (large) KV and indexer caches need no snapshot."""
        return [self.pos, self.cur, self.nxt] + ([self.kacc, self.r_prev] if self.sparse else [])

    # ------------------------------------------------------------------------------------------- generate
    @torch.no_grad()
    def generate_sparse_prefill(self, prompts, maxn, check_every=32, ctx=None):
        """Greedy generation where the PROMPT goes through the same per-token step as generation: every prompt token is
        a query of the sparse decoder too (sink + window + its indexer's top-k in each sparse layer). No dense prefill.
        All rows start at position 0; a row is fed its prompt tokens until its prompt is exhausted, then its own argmax
        tokens. Returns the generated token lists (cut at the first stop token)."""
        B = self.B; assert len(prompts) == B
        Pl = torch.tensor([len(p) for p in prompts], device="cuda"); Pmax = int(Pl.max())
        # ctx: total length cap per row (prompt + generated <= ctx), to match the training context length
        cap = (ctx - Pl).clamp(min=0).clamp(max=maxn) if ctx else torch.full_like(Pl, maxn)
        nsteps = int((Pl - 1 + cap).max())                   # last step that can record a token (rows past their cap record nothing)
        assert nsteps <= self.Tmax
        pbuf = torch.zeros(B, Pmax, dtype=torch.long, device="cuda")
        for b, p in enumerate(prompts): pbuf[b, :len(p)] = p.cuda()
        self.pos.zero_(); self.cur.copy_(pbuf[:, 0])
        if self.sparse: self.r_prev.zero_(); self.kacc.zero_()
        outs = torch.zeros(B, maxn, dtype=torch.long, device="cuda")
        stop = torch.tensor(sorted(self.lm.stop_ids), device="cuda"); rows = torch.arange(B, device="cuda")
        dyn = self.sparse and DYN_PRICE > 0 and hasattr(self, "dyn_cnt")
        if dyn: self.dyn_cnt.zero_(); self.dyn_tok.zero_(); self.dyn_active.fill_(1.)
        for t in range(nsteps):
            self.step()                                       # token at position t -> prediction for position t+1
            p = t + 1
            g = p - Pl                                        # >= 0: the prediction is generated token number g
            ok = (g >= 0) & (g < cap)
            outs[rows[ok], g[ok]] = self.nxt[ok]
            if dyn:                                           # count keys only while a row is live (prompt + generation up to its stop token / cap)
                self.dyn_tok += self.dyn_active
                fin = (ok & torch.isin(self.nxt, stop)) | (g >= cap - 1)
                self.dyn_active.mul_((~fin).float())
            if p < Pmax:                                      # rows still inside their prompt: feed the next prompt token
                inp = p < Pl
                self.cur.copy_(torch.where(inp, pbuf[:, p], self.cur))
            if (t + 1) % check_every == 0:
                gen_done = (g >= cap) | torch.stack([torch.isin(outs[b, :max(0, min(int(g[b]) + 1, int(cap[b])))], stop).any() for b in range(B)])
                if bool(gen_done.all()): break
        res = []
        for row, c in zip(outs.tolist(), cap.tolist()):
            row = row[:c]
            cut = next((i for i, v in enumerate(row) if v in self.lm.stop_ids), len(row))
            res.append(row[:cut])
        return res

    @torch.no_grad()
    def reset_rows(self, rows):
        """start these rows from an empty cache (position 0), as generate_sparse_prefill does for every row."""
        rows = torch.as_tensor(rows, device="cuda", dtype=torch.long)
        self.pos[rows] = 0
        if self.sparse: self.r_prev[rows] = 0; self.kacc.zero_()

    @torch.no_grad()
    def generate_continue(self, appends, maxn, ctx, check_every=32):
        """Multi-turn continuation with the SAME per-token step as generate_sparse_prefill (no dense prefill):
        row b keeps its cache [0, pos_b) and is fed appends[b] (new tokens: tool results, next user turn, the
        assistant header) at positions pos_b, pos_b+1, ..., then its own argmax tokens until a stop token, maxn new
        tokens, or prompt+generated reaching ctx. appends[b] = None/empty: the row is idle (its state is kept).
        On return pos_b points right after the row's stop token, which has been fed (cache and deep state include it),
        so the next call continues the row exactly as one long generation would. Returns (generated lists without
        the stop token, hit_cap flags)."""
        B = self.B; assert len(appends) == B
        A = torch.tensor([0 if a is None else len(a) for a in appends], device="cuda")
        act = A > 0
        start = self.pos.clone()
        cap = (ctx - start - A).clamp(min=0).clamp(max=maxn)
        Amax = int(A.max()); assert Amax > 0
        abuf = torch.zeros(B, Amax, dtype=torch.long, device="cuda")
        for b, a in enumerate(appends):
            if a is not None and len(a): abuf[b, :len(a)] = torch.as_tensor(a, device="cuda")
        fin = ~act | (cap == 0)                               # rows whose state is final (saved below)
        pos_save = self.pos.clone()
        rp_save = self.r_prev.clone() if self.sparse else None
        pending = torch.zeros(B, dtype=torch.bool, device="cuda")   # a stop token was generated, not yet fed
        outs = torch.zeros(B, max(1, maxn), dtype=torch.long, device="cuda")
        glen = torch.zeros(B, dtype=torch.long, device="cuda")
        stop = torch.tensor(sorted(self.lm.stop_ids), device="cuda"); rows = torch.arange(B, device="cuda")
        nsteps = int((A + cap).max()) + 1
        assert int((start + A + cap).max()) < self.Tmax
        self.cur.copy_(torch.where(act, abuf[:, 0], self.cur))
        for t in range(nsteps):
            feeding_stop = pending & ~fin
            self.step()                                       # feeds cur at pos -> prediction nxt for pos+1
            # rows that just fed their stop token: final state = now
            pos_save = torch.where(feeding_stop, self.pos, pos_save)
            if self.sparse: rp_save = torch.where(feeding_stop[:, None], self.r_prev, rp_save)
            fin = fin | feeding_stop
            g = t + 1 - A                                     # >= 0: nxt is generated token number g
            ok = ~fin & ~pending & (g >= 0) & (g < cap)
            outs[rows[ok], g[ok].clamp(max=outs.shape[1] - 1)] = self.nxt[ok]
            glen = torch.where(ok, g + 1, glen)
            is_stop = ok & torch.isin(self.nxt, stop)
            pending = pending | is_stop
            capped = ok & ~is_stop & (g + 1 >= cap)            # ran out of budget without a stop token
            fin = fin | capped
            pos_save = torch.where(capped, self.pos, pos_save)
            nxt_in = t + 1 < A
            self.cur.copy_(torch.where(nxt_in, abuf[:, (t + 1) % Amax], self.cur))
            self.pos.copy_(torch.where(fin, pos_save, self.pos))   # finished rows re-write one slot, never grow
            if (t + 1) % check_every == 0 and bool(fin.all()): break
        self.pos.copy_(pos_save)
        if self.sparse: self.r_prev.copy_(rp_save); self.kacc.zero_()
        res, hit = [], []
        stops = set(self.lm.stop_ids)
        for row, n in zip(outs.tolist(), glen.tolist()):
            row = row[:n]; cut = next((i for i, v in enumerate(row) if v in stops), None)
            res.append(row if cut is None else row[:cut]); hit.append(cut is None)
        return res, [h and bool(a) for h, a in zip(hit, act.tolist())]

    @torch.no_grad()
    def generate(self, prompts, maxn, check_every=32, refresh=0, split=False, rewrite_every=0):
        """prompts: list of B token-id tensors. Greedy until a stop token or maxn new tokens per row.
        refresh=N: every N-th generated token attends densely (control for "missed information stays missed")."""
        assert len(prompts) == self.B and max(len(p) for p in prompts) - 1 + maxn <= self.Tmax
        for b, ids in enumerate(prompts): self.prefill(b, ids.cuda())
        outs = torch.zeros(self.B, maxn, dtype=torch.long, device="cuda")
        stop = torch.tensor(sorted(self.lm.stop_ids), device="cuda")
        for t in range(maxn):
            self.step(dense="split" if split else (bool(refresh) and self.sparse and (t + 1) % refresh == 0)); outs[:, t] = self.nxt
            if rewrite_every and self.sparse and (t + 1) % rewrite_every == 0:     # dense re-encode of the last chunk
                n = rewrite_every; last = torch.stack([ids[-1] for ids in prompts]).cuda()[:, None]
                hist = torch.cat([last, outs[:, :t]], 1)[:, -n:]                       # tokens at positions P_b .. P_b+t, last n
                if getattr(self, "log_drift", None) is not None:              # diagnostic: how far the sparse K/V drifted
                    pidx = (self.pos - n)[:, None] + torch.arange(n, device="cuda")[None]
                    old_k = torch.stack([self.K[li][self.bidx[:, None], :, pidx] for li in self.drift_layers])
                if self.fast: self.rewrite_fast(hist)
                else: self.rewrite_all(hist, self.pos - n)
                if getattr(self, "log_drift", None) is not None:
                    new_k = torch.stack([self.K[li][self.bidx[:, None], :, pidx] for li in self.drift_layers]).float()
                    rel = ((new_k - old_k.float()).norm(dim=-1) / new_k.norm(dim=-1).clamp_min(1e-6)).mean((0, 2, 3))   # [B]
                    self.log_drift.append((t + 1, rel.tolist()))
            if (t + 1) % check_every == 0 and torch.isin(outs[:, :t + 1], stop).any(-1).all(): break
        res = []
        for row in outs.tolist():
            cut = next((i for i, v in enumerate(row) if v in self.lm.stop_ids), len(row))
            res.append(row[:cut])
        return res
