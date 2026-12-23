import os
"""Triton (flash-style) kernels for GatedAttention on one sequence, keys == queries (Tk == T).

Forward : o = softmax over kept keys (keep [T,T] bool, causal), lse per (head, query).
Backward: dq, dk, dv for the kept pairs, and G[t,s] = sum_h p~_h[t,s] * (dO_h[t].v_h[s] - delta_h[t]) for ALL causal
          pairs (p~ = exp(s - lse), the probability the key would get if its gate were opened), accumulated into gbuf.
Same math as sparse._ga_fwd/_ga_bwd (fp32 inputs, tf32 dots as torch does with allow_tf32), no T x T intermediates.
"""
import torch, triton
import triton.language as tl


@triton.jit
def _fwd(Q, K, V, KEEP, O, LSE, T, scale, REP: tl.constexpr, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    m = tl.program_id(0); h = tl.program_id(1); g = h // REP
    rm = m * BM + tl.arange(0, BM); rd = tl.arange(0, D)
    q = tl.load(Q + h * T * D + rm[:, None] * D + rd[None], mask=rm[:, None] < T, other=0.)
    mi = tl.full([BM], -float("inf"), tl.float32); li = tl.zeros([BM], tl.float32); acc = tl.zeros([BM, D], tl.float32)
    for n0 in range(0, (m + 1) * BM, BN):
        rn = n0 + tl.arange(0, BN)
        k = tl.load(K + g * T * D + rn[:, None] * D + rd[None], mask=rn[:, None] < T, other=0.)
        v = tl.load(V + g * T * D + rn[:, None] * D + rd[None], mask=rn[:, None] < T, other=0.)
        kp = tl.load(KEEP + rm[:, None] * T + rn[None], mask=(rm[:, None] < T) & (rn[None] < T), other=0)
        ok = (kp != 0) & (rn[None] <= rm[:, None])
        s = tl.where(ok, tl.dot(q, tl.trans(k)) * scale, -float("inf"))
        mn = tl.maximum(mi, tl.max(s, 1)); mn_safe = tl.where(mn == -float("inf"), 0., mn)
        p = tl.exp(s - mn_safe[:, None]); al = tl.exp(mi - mn_safe)
        li = li * al + tl.sum(p, 1); acc = acc * al[:, None] + tl.dot(p, v); mi = mn
    o = acc / li[:, None]
    tl.store(O + h * T * D + rm[:, None] * D + rd[None], o, mask=rm[:, None] < T)
    tl.store(LSE + h * T + rm, mi + tl.log(li), mask=rm < T)


@triton.jit
def _bwd_dq_g(Q, K, V, KEEP, DO, LSE, DELTA, DQ, G, T, scale, HAS_G: tl.constexpr,
              REP: tl.constexpr, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    m = tl.program_id(0); h = tl.program_id(1); g = h // REP
    rm = m * BM + tl.arange(0, BM); rd = tl.arange(0, D); mrow = rm < T
    q = tl.load(Q + h * T * D + rm[:, None] * D + rd[None], mask=mrow[:, None], other=0.)
    do = tl.load(DO + h * T * D + rm[:, None] * D + rd[None], mask=mrow[:, None], other=0.)
    lse = tl.load(LSE + h * T + rm, mask=mrow, other=0.); dl = tl.load(DELTA + h * T + rm, mask=mrow, other=0.)
    dq = tl.zeros([BM, D], tl.float32)
    for n0 in range(0, (m + 1) * BM, BN):
        rn = n0 + tl.arange(0, BN); mcol = rn < T
        k = tl.load(K + g * T * D + rn[:, None] * D + rd[None], mask=mcol[:, None], other=0.)
        v = tl.load(V + g * T * D + rn[:, None] * D + rd[None], mask=mcol[:, None], other=0.)
        kp = tl.load(KEEP + rm[:, None] * T + rn[None], mask=mrow[:, None] & mcol[None], other=0)
        causal = (rn[None] <= rm[:, None]) & mrow[:, None] & mcol[None]
        s = tl.dot(q, tl.trans(k)) * scale
        pt = tl.where(causal, tl.exp(s - lse[:, None]), 0.)
        dp = tl.dot(do, tl.trans(v)) - dl[:, None]
        if HAS_G:
            tl.store(G + h * T * T + rm[:, None] * T + rn[None], pt * dp, mask=mrow[:, None] & mcol[None])   # per-head G
        ds = tl.where(kp != 0, pt * dp, 0.)
        dq += tl.dot(ds, k)
    tl.store(DQ + h * T * D + rm[:, None] * D + rd[None], dq * scale, mask=mrow[:, None])


@triton.jit
def _bwd_dkdv(Q, K, V, KEEP, DO, LSE, DELTA, DK, DV, T, scale,
              REP: tl.constexpr, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    n = tl.program_id(0); g = tl.program_id(1)
    rn = n * BN + tl.arange(0, BN); rd = tl.arange(0, D); mcol = rn < T
    k = tl.load(K + g * T * D + rn[:, None] * D + rd[None], mask=mcol[:, None], other=0.)
    v = tl.load(V + g * T * D + rn[:, None] * D + rd[None], mask=mcol[:, None], other=0.)
    dk = tl.zeros([BN, D], tl.float32); dv = tl.zeros([BN, D], tl.float32)
    for r in range(REP):
        h = g * REP + r
        for m0 in range((n * BN) // BM * BM, T, BM):
            rm = m0 + tl.arange(0, BM); mrow = rm < T
            q = tl.load(Q + h * T * D + rm[:, None] * D + rd[None], mask=mrow[:, None], other=0.)
            do = tl.load(DO + h * T * D + rm[:, None] * D + rd[None], mask=mrow[:, None], other=0.)
            lse = tl.load(LSE + h * T + rm, mask=mrow, other=0.); dl = tl.load(DELTA + h * T + rm, mask=mrow, other=0.)
            kp = tl.load(KEEP + rm[:, None] * T + rn[None], mask=mrow[:, None] & mcol[None], other=0)
            ok = (kp != 0) & (rn[None] <= rm[:, None]) & mrow[:, None] & mcol[None]
            s = tl.dot(q, tl.trans(k)) * scale
            p = tl.where(ok, tl.exp(s - lse[:, None]), 0.)
            dp = tl.dot(do, tl.trans(v)) - dl[:, None]
            dv += tl.dot(tl.trans(p), do)
            dk += tl.dot(tl.trans(p * dp), q)
    tl.store(DK + g * T * D + rn[:, None] * D + rd[None], dk * scale, mask=mcol[:, None])
    tl.store(DV + g * T * D + rn[:, None] * D + rd[None], dv, mask=mcol[:, None])


@triton.jit
def _bwd_g(Q, K, V, DO, LSE, DELTA, G, T, scale, H, REP: tl.constexpr, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    m = tl.program_id(0); n = tl.program_id(1)
    if n * BN > m * BM + BM - 1:
        return
    rm = m * BM + tl.arange(0, BM); rn = n * BN + tl.arange(0, BN); rd = tl.arange(0, D)
    mrow = rm < T; mcol = rn < T; causal = (rn[None] <= rm[:, None]) & mrow[:, None] & mcol[None]
    acc = tl.zeros([BM, BN], tl.float32)
    for h in tl.range(0, H, num_stages=1, loop_unroll_factor=1):
        g = h // REP
        q = tl.load(Q + h * T * D + rm[:, None] * D + rd[None], mask=mrow[:, None], other=0.)
        do = tl.load(DO + h * T * D + rm[:, None] * D + rd[None], mask=mrow[:, None], other=0.)
        lse = tl.load(LSE + h * T + rm, mask=mrow, other=0.); dl = tl.load(DELTA + h * T + rm, mask=mrow, other=0.)
        k = tl.load(K + g * T * D + rn[:, None] * D + rd[None], mask=mcol[:, None], other=0.)
        v = tl.load(V + g * T * D + rn[:, None] * D + rd[None], mask=mcol[:, None], other=0.)
        pt = tl.where(causal, tl.exp(tl.dot(q, tl.trans(k)) * scale - lse[:, None]), 0.)
        acc += pt * (tl.dot(do, tl.trans(v)) - dl[:, None])
    gp = G + rm[:, None] * T + rn[None]
    tl.store(gp, tl.load(gp, mask=mrow[:, None] & mcol[None], other=0.) + acc, mask=mrow[:, None] & mcol[None])


BM, BN = 64, 64


def ga_fwd(q, k, v, keep, scale):
    """q [H,T,D] fp32, k/v [Hk,T,D] fp32, keep [T,T] bool -> o [H,T,D] fp32, lse [H,T]."""
    H, T, D = q.shape; Hk = k.shape[0]
    o = torch.empty_like(q); lse = torch.empty(H, T, device=q.device)
    _fwd[(triton.cdiv(T, BM), H)](q, k, v, keep.view(torch.uint8), o, lse, T, scale, REP=H // Hk, D=D, BM=BM, BN=BN, num_warps=4, num_stages=2)
    return o, lse


def ga_bwd(q, k, v, keep, o, lse, dO, scale, gbuf=None):
    H, T, D = q.shape; Hk = k.shape[0]; rep = H // Hk; kp = keep.view(torch.uint8)
    delta = (dO * o).sum(-1).contiguous()
    dq = torch.empty_like(q); dk = torch.empty_like(k); dv = torch.empty_like(v)
    if gbuf is not None and os.environ.get("GA_GSUM") == "1":   # sum G over heads in-kernel: no [H,T,T] buffer (8B at T=8192: 8.6 GB/layer)
        _bwd_dq_g[(triton.cdiv(T, BM), H)](q, k, v, kp, dO, lse, delta, dq, dq, T, scale,
                                           HAS_G=False, REP=rep, D=D, BM=BM, BN=BN, num_warps=4, num_stages=1)
        _bwd_g[(triton.cdiv(T, BM), triton.cdiv(T, BN))](q, k, v, dO, lse, delta, gbuf, T, scale, H, REP=rep, D=D, BM=BM, BN=BN, num_warps=4, num_stages=1)
    else:
        gp = torch.zeros(H, T, T, device=q.device) if gbuf is not None else dq   # per-head G (plain stores, no atomics)
        _bwd_dq_g[(triton.cdiv(T, BM), H)](q, k, v, kp, dO, lse, delta, dq, gp, T, scale,
                                           HAS_G=gbuf is not None, REP=rep, D=D, BM=BM, BN=BN, num_warps=4, num_stages=1)
        if gbuf is not None: gbuf += gp.sum(0); del gp
    _bwd_dkdv[(triton.cdiv(T, BN), Hk)](q, k, v, kp, dO, lse, delta, dk, dv, T, scale, REP=rep, D=D, BM=32, BN=BN, num_warps=4, num_stages=1)
    return dq, dk, dv
