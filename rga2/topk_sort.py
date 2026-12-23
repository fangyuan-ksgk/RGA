"""Fused indexer selection for medium k (e.g. 56, 112) with bitonic sorts instead of k unrolled argmax loops
(indexer_select) or logits + torch.topk + several small torch ops (indexer_select_largek).

Stage 1, program (b, c): logits of cache rows [c*CH, (c+1)*CH) (same math as kernels._index_logits), packed as
  int64 = (order-preserving int32 of the fp32 logit) << 32 | row, sorted descending; the chunk's K best are stored.
Stage 2, program (b): the nc*K candidates are sorted the same way; the K best go to sel[b, 1+W:], plus sink and window.
Same contract as kernels.indexer_select: fills sel [B, 1+W+k] int32 (-1 = skip).
Ties between equal logits are broken toward the larger row index (torch.topk's tie order is unspecified).
"""
import torch, triton
import triton.language as tl

NEG = tl.constexpr(-9223372036854775808)          # int64 min: "not selectable"


@triton.jit
def _sel1(Q, Wt, IK, POS, OUT, Wwin, scale, sqb, sqh, swb, sib, sit, sob,
          H: tl.constexpr, HP: tl.constexpr, D: tl.constexpr, K: tl.constexpr, CH: tl.constexpr):
    b = tl.program_id(0); c = tl.program_id(1)
    hi = tl.load(POS + b) - Wwin
    p = tl.arange(0, CH)
    if c * CH > hi:
        tl.store(OUT + b * sob + c * K + p, tl.full([CH], NEG, tl.int64), mask=p < K)
        return
    t = c * CH + p
    h = tl.arange(0, HP); d = tl.arange(0, D)
    q = tl.load(Q + b * sqb + h[:, None] * sqh + d[None, :], mask=(h < H)[:, None], other=0.)
    w = tl.load(Wt + b * swb + h, mask=h < H, other=0.)
    ok = (t > 0) & (t <= hi)
    kk = tl.load(IK + b * sib + t[:, None].to(tl.int64) * sit + d[None, :], mask=ok[:, None], other=0.)
    s = tl.maximum(tl.dot(q, tl.trans(kk)), 0.)
    x = tl.sum(s * w[:, None], 0) * scale
    bits = x.to(tl.int32, bitcast=True)
    key = bits ^ ((bits >> 31) & 0x7fffffff)                       # int32 order == float order
    pk = tl.where(ok, (key.to(tl.int64) << 32) | t.to(tl.int64), NEG)
    pk = tl.sort(pk, descending=True)
    tl.store(OUT + b * sob + c * K + p, pk, mask=p < K)


@triton.jit
def _sel2(CAND, POS, SEL, N, Wwin, scb, ssb, K: tl.constexpr, NP: tl.constexpr, WP: tl.constexpr):
    b = tl.program_id(0); pos = tl.load(POS + b)
    n = tl.arange(0, NP)
    pk = tl.load(CAND + b * scb + n, mask=n < N, other=NEG)
    pk = tl.sort(pk, descending=True)
    idx = tl.where(pk != NEG, (pk & 0xffffffff).to(tl.int32), -1)
    tl.store(SEL + b * ssb + 1 + Wwin + n, idx, mask=n < K)
    wi = tl.arange(0, WP); wp = pos - wi
    tl.store(SEL + b * ssb + 1 + wi, tl.where(wp > 0, wp, -1).to(tl.int32), mask=wi < Wwin)
    tl.store(SEL + b * ssb, 0)


@triton.jit
def _selmid(CIN, COUT, N, sib, sob, K: tl.constexpr, M: tl.constexpr):
    """program (b, g): sort candidates [g*M, (g+1)*M) of row b, keep the K best -> COUT[b, g*K:(g+1)*K]."""
    b = tl.program_id(0); g = tl.program_id(1)
    n = g * M + tl.arange(0, M)
    pk = tl.sort(tl.load(CIN + b * sib + n, mask=n < N, other=NEG), descending=True)
    p = tl.arange(0, M)
    tl.store(COUT + b * sob + g * K + p, pk, mask=p < K)


def indexer_select_sort(q, w, IK, pos, k, W, scale, sel, CH=256):
    """q [B, H, d] bf16 (RoPE'd), w [B, H] fp32, IK [B, T, d] bf16, pos [B] -> fills sel [B, 1+W+k] int32. k <= CH."""
    B, H, D = q.shape; T = IK.shape[1]; nc = triton.cdiv(T, CH)
    assert k <= CH
    cand = torch.empty(B, nc * k, device=q.device, dtype=torch.int64)
    _sel1[(B, nc)](q, w, IK, pos, cand, W, scale, q.stride(0), q.stride(1), w.stride(0), IK.stride(0), IK.stride(1), cand.stride(0),
                   H=H, HP=max(16, triton.next_power_of_2(H)), D=D, K=k, CH=CH, num_warps=4)
    N = nc * k
    while N > SORT_MAX_CAND:                                       # parallel reduction rounds: groups of M candidates -> k each
        M = SORT_MAX_CAND; ng = triton.cdiv(N, M)
        out = torch.empty(B, ng * k, device=q.device, dtype=torch.int64)
        _selmid[(B, ng)](cand, out, N, cand.stride(0), out.stride(0), K=k, M=M, num_warps=8)
        cand, N = out, ng * k
    _sel2[(B,)](cand, pos, sel, N, W, cand.stride(0), sel.stride(0), K=k, NP=max(triton.next_power_of_2(N), triton.next_power_of_2(k)),
                WP=triton.next_power_of_2(W), num_warps=8)
    return sel


SORT_MAX_CAND = 1024     # one program sorts at most this many candidates; longer lists go through parallel reduction rounds (_selmid) first
                         # (a single-program sort of 7k candidates made 4B 1x32768 go 10.2 -> 19.1 ms/step)


def indexer_select_auto(q, w, IK, pos, k, W, scale, sel, CH=None):
    """sort-based selection when the candidate list is short (short caches), else logits + torch.topk.
    Measured, 4B W=16 k=56: 1x2048 8.88 -> 8.15 ms/step; 1x32768 sort-only 19.1 vs 10.2 with torch.topk."""
    from .kernels import indexer_select_largek
    if CH is None: CH = 128 if k <= 128 else 256          # B=1 microbench, k=112: CH 128 vs 256 = 33 vs 39 us (T=4096), 57 vs 64 us (T=32768); same sets
    if k <= CH and k * 2 <= SORT_MAX_CAND:
        return indexer_select_sort(q, w, IK, pos, k, W, scale, sel, CH)
    return indexer_select_largek(q, w, IK, pos, k, W, scale, sel)
