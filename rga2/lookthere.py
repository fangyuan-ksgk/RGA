"""Phase-2 targets judged by the REAL KL of whole key sets (after LookThere, arXiv 2609.04698), instead of trusting the
first-order RGA target. Two variants, called once per training step from rga2.train phase2 --lt {grpo,judge}. Both only need the
frozen model's KL; each backward touches one layer's indexer, whose inputs (r, x) carry no graph.

grpo   Pure LookThere. M masks sampled from the policy: at every layer Gumbel-top-K on score/temp (Plackett-Luce without
       replacement). Reward of row t = -KL_t for generated rows, -mean KL of the trace for prompt rows (no KL of their own).
       Advantage = clip((R - mean_m R) / scale, +-clip), scale = std over
       samples and generated rows of the trace (prompt rows: std over samples). Loss = -mean_{m, row} adv * log pi(sampled keys) / K, summed over layers.
       --lt_ent adds an entropy bonus. Each sample's log pi is evaluated on the states x that this sample's own sparse forward produced.
judge  RGA proposes, KL decides. Candidates: the indexer's own top-K set S, and S with the first m = 1, 2, 4, .., K key pairs swapped
       towards RGA's target top-K(-G) (all layers and rows). Row t takes the candidate with the lowest KL_t (prompt rows: lowest mean
       KL); loss = cross-entropy from the winner's K keys (uniform) to softmax(scores), on the states of the own forward.
Same-row KL also depends on other rows' keys, so the per-row reward is approximate (see analysis/interaction_test.py part C)."""
import torch
import torch.nn.functional as F
from .sparse import sparse_forward, keep_from_order, top_keys, kl_sum


class Tap:
    """An indexer that also records the state entering its layer (bf16, no graph)."""
    def __init__(s, net, j, store): s.net, s.j, s.store = net, j, store
    def score(s, r, x, pos): s.store[s.j] = x.detach().to(torch.bfloat16); return s.net.score(r, x, pos)


@torch.no_grad()
def row_kl(lm, x, tr):
    out = []
    for c in range(tr.P, tr.T - 1, 512):
        e = min(c + 512, tr.T - 1); lf = tr.logp_full[c - tr.P:e - tr.P]
        out.append((lf.exp() * (lf - F.log_softmax(lm.head(x[:, c:e])[0], -1))).sum(-1).float())
    return torch.cat(out)


def scatter(idx, T):
    """[T, n] key indices (-1 = none) -> [T, T] bool."""
    m = torch.zeros(T, T, dtype=torch.bool, device=idx.device); ok = idx >= 0
    r = torch.arange(T, device=idx.device)[:, None].expand_as(idx); m[r[ok], idx[ok]] = True
    return m


def pl_logp(s, cand, sel):
    """Plackett-Luce log-probability of drawing the keys sel [N, K] in this order without replacement. s [N, T] logits, -1 = no key.
    log pi = sum_i s_i - logsumexp(s over candidates not drawn before i)."""
    ok = sel >= 0; idx = sel.clamp_min(0)
    # (scatter with add: padded -1 entries point at index 0, the sink, which is never a candidate)
    chosen = torch.zeros_like(cand, dtype=torch.int8).scatter_add_(1, idx, ok.to(torch.int8)) > 0
    rest = torch.logsumexp(s.masked_fill(~cand | chosen, -1e9), -1, keepdim=True)
    ss = s.gather(1, idx).masked_fill(~ok, -1e9)
    denom = torch.logcumsumexp(torch.cat([rest, ss.flip(1)], 1), 1)[:, 1:].flip(1)       # over {rest, sel_i, .., sel_K}
    return ((ss - denom) * ok).sum(-1)


def grpo_step(lm, tr, L0, nets, K, M=4, temp=0.25, clip=3., ent=0., null=False):
    """accumulates gradients in nets; returns (mean KL per token over the SAMPLED masks, keys/row/layer differing between two samples)."""
    T, nL = tr.T, len(nets); rows = torch.arange(T, device="cuda"); rows = rows[tr.cand.any(-1)]
    R, SEL, X = [], [], []
    with torch.no_grad():
        for _ in range(M):
            xs, sel = {}, {}
            def pick(j, s):
                u = torch.empty_like(s).exponential_().clamp_min(1e-20)
                sel[j] = top_keys(s / temp - u.log(), tr.cand, K); return keep_from_order(tr.base, sel[j], K)
            x, _, _ = sparse_forward(lm, tr, L0, indexers=[Tap(n, j, xs) for j, n in enumerate(nets)], K=K, select=pick)
            kl = row_kl(lm, x, tr); r = torch.full((T,), -float(kl.mean()), device="cuda"); r[tr.P:T - 1] = -kl
            R.append(r); SEL.append(sel); X.append(xs); del x
        R = torch.stack(R)
        if null: R = R.roll(1, 0)      # control: every sample gets the reward of ANOTHER, independently drawn sample
        D = R - R.mean(0); gen = slice(tr.P, T - 1); f = (M / (M - 1)) ** 0.5
        # one scale for all generated rows of the trace (agy: a per-row std would blow tiny-KL noise rows up to full weight);
        # prompt rows share one reward per sample, so they get that reward's own std over the M samples
        sc = torch.full((T,), float(D[:, 0].pow(2).mean().sqrt()) * f, device="cuda"); sc[gen] = D[:, gen].pow(2).mean().sqrt() * f
        adv = (D / sc.clamp_min(1e-6)).clamp(-clip, clip)
        # sample diversity: keys per row and layer of sample 0 that sample 1 did not draw (0 = policy collapsed)
        div = sum(float(((SEL[0][j][rows][:, :, None] != SEL[1][j][rows][:, None, :]).all(-1) & (SEL[0][j][rows] >= 0)).float().sum(-1).mean()) for j in range(nL)) / nL
        adv[:, T - 1] = 0.                                                                # the last row predicts nothing
    for j in range(nL):
        for m in range(M):
            s = nets[j].score(tr.r, X[m][j].float(), tr.pos)[rows] / temp
            loss = -(adv[m][rows] * pl_logp(s, tr.cand[rows], SEL[m][j][rows])).mean() / (K * M)
            if ent:                                    # entropy bonus on softmax(score / temp) over the candidates, against collapse
                lp = F.log_softmax(s.masked_fill(~tr.cand[rows], -1e9), -1); loss = loss + ent * (lp.exp() * lp).sum(-1).mean() / M
            loss.backward()
            del s
    return -float(R[:, tr.P:T - 1].mean()), div


def judge_step(lm, tr, L0, nets, K):
    """accumulates gradients in nets; returns (own KL per token, share of generated rows where a swap beat the own set)."""
    T, nL = tr.T, len(nets); rows = torch.arange(T, device="cuda"); rows = rows[tr.cand.any(-1)]
    G = [torch.zeros(T, T, device="cuda") for _ in range(nL)]; xs = {}
    class NoGrad(Tap):
        def score(s, r, x, pos):
            with torch.no_grad(): return super().score(r, x, pos)
    x, S, _ = sparse_forward(lm, tr, L0, indexers=[NoGrad(n, j, xs) for j, n in enumerate(nets)], K=K, gbufs=G)
    kl_sum(lm, x, tr).backward(); r0 = row_kl(lm, x.detach(), tr); del x
    with torch.no_grad():
        add, rem = [], []
        for j in range(nL):
            V = -G[j]; Sx = S[j] & ~tr.base; Tx = scatter(top_keys(V, tr.cand, K), T)
            add.append(top_keys(V, Tx & ~Sx, K)); rem.append(top_keys(-V, Sx & ~Tx, K)); G[j] = None
        swap = lambda j, m: (S[j] & ~scatter(rem[j][:, :m], T)) | scatter(add[j][:, :m], T)
        ms = [m for m in (1, 2, 4, 8, 16, 32, 64, 128) if m < K] + [K]; R = [r0]
        for m in ms:
            y, _, _ = sparse_forward(lm, tr, L0, keeps=[swap(j, m) for j in range(nL)]); R.append(row_kl(lm, y, tr)); del y
        R = torch.stack(R); ch = torch.full((T,), int(R.mean(1).argmin()), device="cuda"); ch[tr.P:T - 1] = R.argmin(0)
    for j in range(nL):
        with torch.no_grad():
            win = S[j].clone()
            for i, m in enumerate(ms, 1):
                w = ch == i
                if w.any(): win[w] = swap(j, m)[w]
            tgt = (win & tr.cand)[rows].float(); tgt = tgt / tgt.sum(-1, keepdim=True).clamp_min(1.)
        logp = F.log_softmax(nets[j].score(tr.r, xs[j].float(), tr.pos)[rows].masked_fill(~tr.cand[rows], -1e4), -1)
        (-(tgt * logp).sum(-1).mean()).backward(); del logp, tgt, win
    return float(r0.mean()), float((ch[tr.P:T - 1] > 0).float().mean())
