"""Triton kernels for sparse decoding (A100-compatible stand-ins for FlashMLA-sparse / DeepGEMM-style ops).

sparse_attn_decode: one query token per row, GQA. For each (row b, kv head h) the program reads only the selected
    cache rows K[b, h, idx[b, :], :] (token-level "page size 1" access), so nothing is gathered into a temporary.
topk_chunked: exact row-wise top-k for small k: stage 1 takes the k best of every chunk of 1024 (k max-reductions in
    registers), stage 2 is torch.topk over the few candidates."""
import math
import torch
import triton
import triton.language as tl


@triton.jit
def _sparse_attn_kernel(Q, K, V, IDX, O, S, scale,
                        sqb, sqh, skb, skh, skt, sib, sob, soh,
                        G: tl.constexpr, GP: tl.constexpr, D: tl.constexpr, SP: tl.constexpr):
    b = tl.program_id(0); h = tl.program_id(1)
    g = tl.arange(0, GP); d = tl.arange(0, D); s = tl.arange(0, SP)
    q = tl.load(Q + b * sqb + (h * G + g)[:, None] * sqh + d[None, :], mask=(g < G)[:, None], other=0.)      # [GP, D]
    idx = tl.load(IDX + b * sib + s, mask=s < S, other=-1)                                                     # [SP]
    valid = idx >= 0
    rows = tl.where(valid, idx, 0).to(tl.int64)
    k = tl.load(K + b * skb + h * skh + rows[:, None] * skt + d[None, :], mask=valid[:, None], other=0.)       # [SP, D]
    sc = tl.dot(q, tl.trans(k)) * scale                                                                         # [GP, SP]
    sc = tl.where(valid[None, :], sc, -float("inf"))
    m = tl.max(sc, 1)
    p = tl.exp(sc - m[:, None])
    p = p / tl.sum(p, 1)[:, None]
    v = tl.load(V + b * skb + h * skh + rows[:, None] * skt + d[None, :], mask=valid[:, None], other=0.)       # [SP, D]
    o = tl.dot(p, v.to(tl.float32))                                                                              # [GP, D], tf32 like SDPA's fp32 accumulate
    tl.store(O + b * sob + (h * G + g)[:, None] * soh + d[None, :], o.to(O.dtype.element_ty), mask=(g < G)[:, None])


def sparse_attn_decode(q, K, V, idx):
    """q [B, H, D]; K, V [B, Hk, T, D] (one layer's cache, last dim contiguous); idx [B, S] int (-1 = skip) -> [B, H, D]."""
    B, H, D = q.shape; Hk = K.shape[1]; G = H // Hk; S = idx.shape[1]
    o = torch.empty_like(q)
    _sparse_attn_kernel[(B, Hk)](q, K, V, idx, o, S, 1 / math.sqrt(D),
                                 q.stride(0), q.stride(1), K.stride(0), K.stride(1), K.stride(2), idx.stride(0), o.stride(0), o.stride(1),
                                 G=G, GP=max(16, triton.next_power_of_2(G)), D=D, SP=max(16, triton.next_power_of_2(S)), num_warps=4)
    return o


@triton.jit
def _topk_stage1(X, OV, OI, T, sxb, sob, K: tl.constexpr, CH: tl.constexpr):
    b = tl.program_id(0); c = tl.program_id(1)
    offs = c * CH + tl.arange(0, CH)
    x = tl.load(X + b * sxb + offs, mask=offs < T, other=-float("inf")).to(tl.float32)
    for j in tl.static_range(K):
        m = tl.max(x, 0)
        i = tl.argmax(x, 0)
        tl.store(OV + b * sob + c * K + j, m)
        tl.store(OI + b * sob + c * K + j, c * CH + i)
        x = tl.where(tl.arange(0, CH) == i, -float("inf"), x)


def topk_chunked(x, k, CH=1024):
    """exact top-k values/indices along the last dim of x [B, T] (k small)."""
    B, T = x.shape; nc = triton.cdiv(T, CH)
    ov = torch.empty(B, nc * k, device=x.device, dtype=torch.float32); oi = torch.empty(B, nc * k, device=x.device, dtype=torch.int64)
    _topk_stage1[(B, nc)](x, ov, oi, T, x.stride(0), ov.stride(0), K=k, CH=CH, num_warps=4)
    v, j = torch.topk(ov, k, -1)
    return v, torch.gather(oi, 1, j)


@triton.jit
def _dense_decode_kernel(Q, K, V, LEN, ROW, OM, OL, OO, scale,
                         sqb, sqh, skb, skh, skt, smb, smh, smg, sob, soh, sog,
                         G: tl.constexpr, GP: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, CHUNK: tl.constexpr):
    """split-K decoding attention: program (b, h, c) covers cache rows [c*CHUNK, (c+1)*CHUNK) up to LEN[b];
    writes its partial max / sum-exp / unnormalised output, merged afterwards."""
    b = tl.program_id(0); h = tl.program_id(1); c = tl.program_id(2)
    n = tl.load(LEN + b); cb = tl.load(ROW + b).to(tl.int64)                 # cache row read by query row b
    g = tl.arange(0, GP); d = tl.arange(0, D)
    q = tl.load(Q + b * sqb + (h * G + g)[:, None] * sqh + d[None, :], mask=(g < G)[:, None], other=0.)
    m = tl.full([GP], -float("inf"), tl.float32); l = tl.zeros([GP], tl.float32); acc = tl.zeros([GP, D], tl.float32)
    start = c * CHUNK
    for t0 in range(start, start + CHUNK, BT):
        if t0 < n:
            t = t0 + tl.arange(0, BT); ok = t < n
            k = tl.load(K + cb * skb + h * skh + t[:, None] * skt + d[None, :], mask=ok[:, None], other=0.)
            s = tl.dot(q, tl.trans(k)) * scale
            s = tl.where(ok[None, :], s, -float("inf"))
            m_new = tl.maximum(m, tl.max(s, 1))
            alpha = tl.exp(m - m_new); p = tl.exp(s - m_new[:, None])
            v = tl.load(V + cb * skb + h * skh + t[:, None] * skt + d[None, :], mask=ok[:, None], other=0.)
            acc = acc * alpha[:, None] + tl.dot(p, v.to(tl.float32))
            l = l * alpha + tl.sum(p, 1); m = m_new
    gm = g < G
    tl.store(OM + b * smb + h * smh + c * smg + g, m, mask=gm)
    tl.store(OL + b * smb + h * smh + c * smg + g, l, mask=gm)
    tl.store(OO + b * sob + h * soh + c * sog + g[:, None] * D + d[None, :], acc, mask=gm[:, None])


def dense_attn_decode(q, K, V, length, chunk=1024, row=None):
    """q [B, H, D]; K, V [Bc, Hk, T, D]; length [B] int (rows 0..length-1 are attended) -> [B, H, D].
    row [B] int: cache row each query row reads (default: the same index; lets n queries of a chunk share a row)."""
    B, H, D = q.shape; Hk, T = K.shape[1], K.shape[2]
    G = H // Hk; GP = max(16, triton.next_power_of_2(G))
    if row is None: row = torch.arange(B, device=q.device, dtype=torch.int32)
    nc = triton.cdiv(T, chunk)
    om = torch.empty(B, Hk, nc, GP, device=q.device); ol = torch.empty_like(om)
    oo = torch.empty(B, Hk, nc, GP, D, device=q.device)
    _dense_decode_kernel[(B, Hk, nc)](q, K, V, length, row, om, ol, oo, 1 / math.sqrt(D),
                                      q.stride(0), q.stride(1), K.stride(0), K.stride(1), K.stride(2),
                                      om.stride(0), om.stride(1), om.stride(2), oo.stride(0), oo.stride(1), oo.stride(2),
                                      G=G, GP=GP, D=D, BT=64, CHUNK=chunk, num_warps=4)
    om, ol, oo = om[..., :G], ol[..., :G], oo[..., :G, :]
    M = om.max(2, keepdim=True).values; w = torch.exp(om - M)                         # chunks past the length: -inf -> 0
    out = (oo * w[..., None]).sum(2) / (ol * w).sum(2)[..., None]
    return out.reshape(B, H, D).to(q.dtype)


# ------------------------------------------------------------------------------------------------ fused indexer
@triton.jit
def _index_topk1(Q, Wt, IK, POS, OV, OI, Wwin, scale, sqb, sqh, swb, sib, sit, sob,
                 H: tl.constexpr, HP: tl.constexpr, D: tl.constexpr, K: tl.constexpr, CH: tl.constexpr):
    """DeepGEMM-style indexer logits fused with top-k stage 1. Program (b, c) scores cache rows [c*CH, (c+1)*CH):
    logit_t = scale * sum_h w_h ReLU(q_h . k_t), only for selectable rows 0 < t <= pos - W, and keeps the chunk's k best.
    Chunks with no selectable row skip the loads."""
    b = tl.program_id(0); c = tl.program_id(1)
    hi = tl.load(POS + b) - Wwin                                    # last selectable row
    j = tl.arange(0, K)
    if c * CH > hi:
        tl.store(OV + b * sob + c * K + j, tl.full([K], -float("inf"), tl.float32))
        tl.store(OI + b * sob + c * K + j, tl.zeros([K], tl.int32))
        return
    h = tl.arange(0, HP); d = tl.arange(0, D); t = c * CH + tl.arange(0, CH)
    q = tl.load(Q + b * sqb + h[:, None] * sqh + d[None, :], mask=(h < H)[:, None], other=0.)                # [HP, D]
    w = tl.load(Wt + b * swb + h, mask=h < H, other=0.)                                                        # [HP]
    ok = (t > 0) & (t <= hi)
    kk = tl.load(IK + b * sib + t[:, None].to(tl.int64) * sit + d[None, :], mask=ok[:, None], other=0.)      # [CH, D]
    s = tl.maximum(tl.dot(q, tl.trans(kk)), 0.)                                                               # [HP, CH]
    x = tl.sum(s * w[:, None], 0) * scale
    x = tl.where(ok, x, -float("inf"))
    ar = tl.arange(0, CH)
    vs = tl.full([K], -float("inf"), tl.float32); ix = tl.zeros([K], tl.int32)
    for jj in tl.static_range(K):
        m = tl.max(x, 0); i = tl.argmax(x, 0)
        vs = tl.where(j == jj, m, vs); ix = tl.where(j == jj, c * CH + i, ix)
        x = tl.where(ar == i, -float("inf"), x)
    tl.store(OV + b * sob + c * K + j, vs)
    tl.store(OI + b * sob + c * K + j, ix)


@triton.jit
def _index_topk2(OV, OI, POS, SEL, N, Wwin, sob, ssb, K: tl.constexpr, NP: tl.constexpr, WP: tl.constexpr):
    """top-k stage 2 + build the attention index list  [sink 0, window pos..pos-W+1 (>0), top-k]  (-1 = skip)."""
    b = tl.program_id(0); pos = tl.load(POS + b)
    n = tl.arange(0, NP)
    x = tl.load(OV + b * sob + n, mask=n < N, other=-float("inf")); ii = tl.load(OI + b * sob + n, mask=n < N, other=0)
    for jj in tl.static_range(K):
        m = tl.max(x, 0); a = tl.argmax(x, 0)
        idx = tl.sum(tl.where(n == a, ii, 0), 0)
        tl.store(SEL + b * ssb + 1 + Wwin + jj, tl.where(m > -float("inf"), idx, -1))
        x = tl.where(n == a, -float("inf"), x)
    wi = tl.arange(0, WP); wp = pos - wi
    tl.store(SEL + b * ssb + 1 + wi, tl.where(wp > 0, wp, -1).to(tl.int32), mask=wi < Wwin)
    tl.store(SEL + b * ssb, 0)


def indexer_select(q, w, IK, pos, k, W, scale, sel, CH=256):
    """q [B, H, d] bf16 (RoPE'd), w [B, H] fp32, IK [B, T, d] bf16, pos [B] -> fills sel [B, 1+W+k] int32."""
    B, H, D = q.shape; T = IK.shape[1]; nc = triton.cdiv(T, CH)
    ov = torch.empty(B, nc * k, device=q.device, dtype=torch.float32); oi = torch.empty(B, nc * k, device=q.device, dtype=torch.int32)
    _index_topk1[(B, nc)](q, w, IK, pos, ov, oi, W, scale, q.stride(0), q.stride(1), w.stride(0), IK.stride(0), IK.stride(1), ov.stride(0),
                          H=H, HP=max(16, triton.next_power_of_2(H)), D=D, K=k, CH=CH, num_warps=4)
    _index_topk2[(B,)](ov, oi, pos, sel, nc * k, W, ov.stride(0), sel.stride(0), K=k, NP=triton.next_power_of_2(nc * k),
                       WP=triton.next_power_of_2(W), num_warps=4)
    return sel


@triton.jit
def _kv_write(Kn, Vn, KC, VC, POS, ROW, snb, snh, svb, svh, skb, skh, skt, D: tl.constexpr):
    b = tl.program_id(0); h = tl.program_id(1); d = tl.arange(0, D)
    p = tl.load(POS + b).to(tl.int64); cb = tl.load(ROW + b).to(tl.int64)
    tl.store(KC + cb * skb + h * skh + p * skt + d, tl.load(Kn + b * snb + h * snh + d))
    tl.store(VC + cb * skb + h * skh + p * skt + d, tl.load(Vn + b * svb + h * svh + d))


def kv_write(k, v, KC, VC, pos, row=None):
    """k, v [B, Hk, D] (last dim contiguous) -> KC/VC [B, Hk, T, D] at row pos[b]; one launch for both."""
    B, Hk, D = k.shape; assert k.stride(2) == v.stride(2) == 1 and KC.stride() == VC.stride()
    if row is None: row = torch.arange(B, device=k.device, dtype=torch.int32)
    _kv_write[(B, Hk)](k, v, KC, VC, pos, row, k.stride(0), k.stride(1), v.stride(0), v.stride(1), KC.stride(0), KC.stride(1), KC.stride(2), D=D, num_warps=1)


@triton.jit
def _chunk_attn_kernel(Q, K, V, P0, OM, OL, OO, scale,
                       sqb, sqh, sqn, skb, skh, skt, smb, smh, smc, sob, soh, soc,
                       NG: tl.constexpr, QB: tl.constexpr, NQB: tl.constexpr, G: tl.constexpr, D: tl.constexpr,
                       BT: tl.constexpr, CHUNK: tl.constexpr):
    """chunked-prefill attention: program (b, h*NQB + qb, c) handles QB query rows (row r = i*G + g: chunk token i,
    head g of kv head h), so each cache tile is read once per QB rows. Row r sees cache rows 0 .. p0[b]+i.
    Writes partial max / sum-exp / output for split-K merging."""
    b = tl.program_id(0); hq = tl.program_id(1); c = tl.program_id(2)
    h = hq // NQB; qb = hq % NQB
    p0 = tl.load(P0 + b)
    r = qb * QB + tl.arange(0, QB); d = tl.arange(0, D)
    i = r // G; g = r % G; okr = r < NG
    q = tl.load(Q + b * sqb + (h * G + g)[:, None] * sqh + i[:, None] * sqn + d[None, :], mask=okr[:, None], other=0.)
    lim = p0 + i
    hi = p0 + tl.minimum(qb * QB + QB, NG) // G                      # one past the last row any query here can see
    m = tl.full([QB], -float("inf"), tl.float32); l = tl.zeros([QB], tl.float32); acc = tl.zeros([QB, D], tl.float32)
    start = c * CHUNK
    for t0 in range(start, start + CHUNK, BT):
        if t0 < hi:
            t = t0 + tl.arange(0, BT)
            k = tl.load(K + b * skb + h * skh + t[:, None] * skt + d[None, :], mask=(t < hi)[:, None], other=0.)
            s = tl.dot(q, tl.trans(k)) * scale
            s = tl.where(t[None, :] <= lim[:, None], s, -float("inf"))
            m_new = tl.maximum(m, tl.max(s, 1))
            m_safe = tl.where(m_new == -float("inf"), 0., m_new)
            alpha = tl.exp(m - m_safe); p = tl.exp(s - m_safe[:, None])
            v = tl.load(V + b * skb + h * skh + t[:, None] * skt + d[None, :], mask=(t < hi)[:, None], other=0.)
            acc = acc * alpha[:, None] + tl.dot(p, v.to(tl.float32))
            l = l * alpha + tl.sum(p, 1); m = m_new
    tl.store(OM + b * smb + h * smh + c * smc + r, m, mask=okr)
    tl.store(OL + b * smb + h * smh + c * smc + r, l, mask=okr)
    tl.store(OO + b * sob + h * soh + c * soc + r[:, None] * D + d[None, :], acc, mask=okr[:, None])


def chunk_attn(q, K, V, p0, chunk=1024):
    """q [B, H, n, D] (chunk queries at positions p0[b]+i); K, V [B, Hk, T, D] already holding the chunk's own keys
    -> [B, H, n, D], causal."""
    B, H, n, D = q.shape; Hk, T = K.shape[1], K.shape[2]; G = H // Hk; NG = n * G
    QB = min(64, max(16, triton.next_power_of_2(NG))); NQB = triton.cdiv(NG, QB); NGP = NQB * QB
    nc = triton.cdiv(T, chunk)
    om = torch.empty(B, Hk, nc, NGP, device=q.device); ol = torch.empty_like(om)
    oo = torch.empty(B, Hk, nc, NGP, D, device=q.device)
    _chunk_attn_kernel[(B, Hk * NQB, nc)](q, K, V, p0, om, ol, oo, 1 / math.sqrt(D),
                                          q.stride(0), q.stride(1), q.stride(2), K.stride(0), K.stride(1), K.stride(2),
                                          om.stride(0), om.stride(1), om.stride(2), oo.stride(0), oo.stride(1), oo.stride(2),
                                          NG=NG, QB=QB, NQB=NQB, G=G, D=D, BT=32, CHUNK=chunk, num_warps=4)
    om, ol, oo = om[..., :NG], ol[..., :NG], oo[..., :NG, :]
    M = om.max(2, keepdim=True).values; w = torch.exp(om - M)
    out = (oo * w[..., None]).sum(2) / (ol * w).sum(2)[..., None]                      # [B, Hk, NG, D], row = i*G+g
    return out.view(B, Hk, n, G, D).permute(0, 1, 3, 2, 4).reshape(B, H, n, D).to(q.dtype)


# ------------------------------------------------------------------------------------------------ large-k path
@triton.jit
def _index_logits(Q, Wt, IK, POS, L, Wwin, scale, sqb, sqh, swb, sib, sit, slb,
                  H: tl.constexpr, HP: tl.constexpr, D: tl.constexpr, CH: tl.constexpr):
    """indexer logits for cache rows [c*CH, (c+1)*CH) written to L[b, t] (-inf where not selectable). For large k:
    the k-way selection is then done by torch.topk (radix select) instead of k unrolled max-reductions."""
    b = tl.program_id(0); c = tl.program_id(1)
    hi = tl.load(POS + b) - Wwin
    t = c * CH + tl.arange(0, CH)
    if c * CH > hi:
        tl.store(L + b * slb + t, tl.full([CH], -float("inf"), tl.float32))
        return
    h = tl.arange(0, HP); d = tl.arange(0, D)
    q = tl.load(Q + b * sqb + h[:, None] * sqh + d[None, :], mask=(h < H)[:, None], other=0.)
    w = tl.load(Wt + b * swb + h, mask=h < H, other=0.)
    ok = (t > 0) & (t <= hi)
    kk = tl.load(IK + b * sib + t[:, None].to(tl.int64) * sit + d[None, :], mask=ok[:, None], other=0.)
    s = tl.maximum(tl.dot(q, tl.trans(kk)), 0.)
    tl.store(L + b * slb + t, tl.where(ok, tl.sum(s * w[:, None], 0) * scale, -float("inf")))


def indexer_select_largek(q, w, IK, pos, k, W, scale, sel, CH=256):
    """same contract as indexer_select (fills sel [B, 1+W+k]); logits kernel + torch.topk, any k."""
    B, H, D = q.shape; T = IK.shape[1]; nc = triton.cdiv(T, CH)
    L = torch.empty(B, nc * CH, device=q.device, dtype=torch.float32)
    _index_logits[(B, nc)](q, w, IK, pos, L, W, scale, q.stride(0), q.stride(1), w.stride(0), IK.stride(0), IK.stride(1), L.stride(0),
                           H=H, HP=max(16, triton.next_power_of_2(H)), D=D, CH=CH, num_warps=4)
    ke = min(k, L.shape[1])
    v, i = torch.topk(L, ke, -1, sorted=False)
    if ke < k: sel[:, 1 + W + ke:] = -1                                  # cache shorter than k: pad
    win = pos[:, None] - torch.arange(W, device=q.device)[None]
    sel[:, 0] = 0
    sel[:, 1:1 + W] = torch.where(win > 0, win, -1).to(torch.int32)
    sel[:, 1 + W:1 + W + ke] = torch.where(torch.isfinite(v), i, -1).to(torch.int32)
    return sel


@triton.jit
def _sparse_attn_tiled(Q, K, V, IDX, O, S, scale, sqb, sqh, skb, skh, skt, sib, sob, soh,
                       G: tl.constexpr, GP: tl.constexpr, D: tl.constexpr, BS: tl.constexpr):
    """sparse decode attention over an index list of any length S: loop over blocks of BS indices with online softmax
    (the original kernel keeps all S rows in registers, which spills for large k)."""
    b = tl.program_id(0); h = tl.program_id(1)
    g = tl.arange(0, GP); d = tl.arange(0, D)
    q = tl.load(Q + b * sqb + (h * G + g)[:, None] * sqh + d[None, :], mask=(g < G)[:, None], other=0.)
    m = tl.full([GP], -float("inf"), tl.float32); l = tl.zeros([GP], tl.float32); acc = tl.zeros([GP, D], tl.float32)
    for s0 in range(0, S, BS):
        s = s0 + tl.arange(0, BS)
        idx = tl.load(IDX + b * sib + s, mask=s < S, other=-1); valid = idx >= 0
        rows = tl.where(valid, idx, 0).to(tl.int64)
        k = tl.load(K + b * skb + h * skh + rows[:, None] * skt + d[None, :], mask=valid[:, None], other=0.)
        sc = tl.where(valid[None, :], tl.dot(q, tl.trans(k)) * scale, -float("inf"))
        m_new = tl.maximum(m, tl.max(sc, 1)); m_safe = tl.where(m_new == -float("inf"), 0., m_new)
        alpha = tl.exp(m - m_safe); p = tl.exp(sc - m_safe[:, None])
        v = tl.load(V + b * skb + h * skh + rows[:, None] * skt + d[None, :], mask=valid[:, None], other=0.)
        acc = acc * alpha[:, None] + tl.dot(p, v.to(tl.float32)); l = l * alpha + tl.sum(p, 1); m = m_new
    o = acc / l[:, None]
    tl.store(O + b * sob + (h * G + g)[:, None] * soh + d[None, :], o.to(O.dtype.element_ty), mask=(g < G)[:, None])


def sparse_attn_decode_tiled(q, K, V, idx, BS=64):
    B, H, D = q.shape; Hk = K.shape[1]; G = H // Hk; S = idx.shape[1]
    o = torch.empty_like(q)
    _sparse_attn_tiled[(B, Hk)](q, K, V, idx, o, S, 1 / math.sqrt(D), q.stride(0), q.stride(1), K.stride(0), K.stride(1), K.stride(2),
                                idx.stride(0), o.stride(0), o.stride(1), G=G, GP=max(16, triton.next_power_of_2(G)), D=D, BS=BS, num_warps=4)
    return o
