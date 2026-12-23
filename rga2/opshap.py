"""OperatorSHAP / FastSHAP-style gradient (after arXiv 2606.28065): regress the MEASURED value of random key sets on a sum of per-key
scores, E_S[(v_t(S) - sum_{s in S} phi_t(s))^2]. Differences from the paper (ours): sets are drawn near the real budget (K keys per
row, Gumbel-top-K on the layer-mean score / temp), not uniformly; one set is shared by all layers (as in offline RGA / phase 1: 34x
fewer simultaneous choices than rga2.lookthere, where every layer draws its own); v and the prediction are centred over the M sets
(a free intercept per row); phi = alpha * layer-mean score, alpha >= 0 fitted per trace by least squares and held fixed, because
indexer scores have no KL unit. v_t = -KL_t for generated rows, -mean KL for prompt rows, scaled as in lookthere.grpo_step."""
import torch
from .sparse import sparse_forward, keep_from_order, top_keys
from .lookthere import Tap, row_kl


def shap_step(lm, tr, L0, nets, K, M=4, temp=0.25, null=False, noq=False):
    """accumulates gradients in nets; returns (mean KL per token over the sets, alpha, R^2 of the fit on generated rows, KL per token of
    the indexer's own top-K, the number the RGA run logs)."""
    T, nL = tr.T, len(nets); ok = tr.cand.any(-1).clone(); ok[T - 1] = False; rows = ok.nonzero()[:, 0]; gen = slice(tr.P, T - 1)
    V, P, SEL, X = [], [], [], []
    with torch.no_grad():
        acc = torch.zeros(T, T, device="cuda")
        def own(j, s): acc.add_(s.float() / nL); return keep_from_order(tr.base, top_keys(s, tr.cand, K), K)
        x, _, _ = sparse_forward(lm, tr, L0, indexers=nets, K=K, select=own); kl_own = float(row_kl(lm, x, tr).mean()); del x               # layer-mean score at the indexer's own state
        for _ in range(M):
            u = torch.empty_like(acc).exponential_().clamp_min(1e-20)
            sel = top_keys(acc / temp - u.log(), tr.cand, K); mask = keep_from_order(tr.base, sel, K); del u
            xs = {}; p = torch.zeros(T, device="cuda")
            def pick(j, s): p.add_((s.float().gather(1, sel.clamp_min(0)) * (sel >= 0)).sum(-1) / nL); return mask
            x, _, _ = sparse_forward(lm, tr, L0, indexers=[Tap(n, j, xs) for j, n in enumerate(nets)], K=K, select=pick)
            kl = row_kl(lm, x, tr); v = torch.full((T,), -float(kl.mean()), device="cuda"); v[gen] = -kl
            V.append(v); P.append(p); SEL.append(sel); X.append(xs); del x
        V, P = torch.stack(V), torch.stack(P)
        if null: V = V.roll(1, 0)      # control: every set gets the value of ANOTHER, independently drawn set
        D, Q = V - V.mean(0), P - P.mean(0); f = (M / (M - 1)) ** 0.5
        sc = torch.full((T,), float(D[:, 0].pow(2).mean().sqrt()) * f, device="cuda"); sc[gen] = D[:, gen].pow(2).mean().sqrt() * f
        Y = D / sc.clamp_min(1e-6)
        al = float(((Y * Q)[:, rows].sum() / Q[:, rows].pow(2).sum().clamp_min(1e-9)).clamp_min(0.))
        E = Y - al * Q; r2 = 1 - float(E[:, gen].pow(2).sum() / Y[:, gen].pow(2).sum().clamp_min(1e-9))
        # d loss / d (sum of layer j's scores in the set), without the factor alpha: a positive per-trace scale, dropped so that traces
        # with alpha near or at 0 are not weighted differently (agy 2026-12-22)
        c = -2 * (Y if noq else E) / (nL * M * len(rows))   # noq (ours, not the paper): drop the alpha * Q part, which uses no measured KL and shrinks
                                                            # the score spread; what is left raises scores of keys in better-than-average sets
    for j in range(nL):
        for m in range(M):
            s = nets[j].score(tr.r, X[m][j].float(), tr.pos)[rows]; idx = SEL[m][rows]
            (c[m][rows] * (s.gather(1, idx.clamp_min(0)) * (idx >= 0)).sum(-1)).sum().backward(); del s
    return -float(V[:, gen].mean()), al, r2, kl_own
