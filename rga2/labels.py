"""Offline labels (computed once per training trace, saved to disk).

A. offline_rga  (used by phase 1, and by phase 2 as the anchor term for 4B/8B)
   ONE mask shared by all sparse layers; G summed over layers. Start from sink + window and greedily add keys in
   rounds, re-measuring G after every round (recursive gradient attribution, RGA). Default schedule: 8 rounds of 4,
   4 of 8, 4 of 16 = 128 keys per query, 17 forward/backward passes. Output: per-query key order [T, 128].

B. layer_sequential  (used by phase 2 as the anchor term for the 0.6B model)
   One mask PER layer. Start every layer from n0 keys, then go through the layers g at a time: measure G with the
   current masks, add `add` keys to each layer of the group, move to the next group (the next measurement already
   sees this group's change). This avoids changing all layers at once, which is where one-shot G breaks down
   (cross-layer interaction). Start options: the first n0 keys of label A (shared), or the n0 keys a trained
   indexer picks itself in each layer (DAgger-style; targets then sit near the states the indexer visits).
   Output: per-layer key order [n_layers, T, n_keep + tail]: start keys, added keys, then the rest by the last -G."""
import torch
from .sparse import gate_gradients, eval_kl, keep_from_order, top_keys, sparse_forward

SCHEDULE = [4] * 8 + [8] * 4 + [16] * 4


def offline_rga(lm, tr, L0, schedule=SCHEDULE):
    nL = lm.n_layers - L0
    keep, picks, kls = tr.base.clone(), [], []
    for n_add in schedule:
        G, kl = gate_gradients(lm, tr, L0, [keep] * nL); kls.append(kl)
        sel = top_keys(-sum(G), tr.cand & ~keep, n_add)                       # this round's keys, best first
        keep = keep_from_order(keep, sel, n_add); picks.append(sel)
    kls.append(eval_kl(lm, tr, L0, keeps=[keep] * nL))
    return torch.cat(picks, 1), kls                                           # [T, sum(schedule)], KL per round


def layer_sequential(lm, tr, L0, start, n_add=8, group=2, tail=48, indexers=None, rga_order=None):
    """start: 'rga' (first n0 keys of rga_order, shared) or 'indexer' (each layer's own top-n0 from `indexers`).
    n0 is 8 in both cases (16 kept keys per layer in total)."""
    nL, n0 = lm.n_layers - L0, 8
    if start == "rga":
        first = [rga_order[:, :n0].to(tr.ids.device).long()] * nL
    else:
        with torch.no_grad(): _, _, S = sparse_forward(lm, tr, L0, indexers=indexers, K=n0)
        first = [top_keys(s, tr.cand, n0) for s in S]
    keeps = [keep_from_order(tr.base, f, n0) for f in first]
    orders = [None] * nL
    for g0 in range(0, nL, group):
        G, _ = gate_gradients(lm, tr, L0, keeps)
        for j in range(g0, min(g0 + group, nL)):
            added = top_keys(-G[j], tr.cand & ~keeps[j], n_add)
            keeps[j] = keep_from_order(keeps[j], added, n_add)
            rest = top_keys(-G[j], tr.cand & ~keeps[j], tail)                # tail: the rest by this layer's -G
            orders[j] = torch.cat([first[j], added, rest], 1)
        del G
    return torch.stack(orders), eval_kl(lm, tr, L0, keeps=keeps)


def greedy_sweeps(lm, tr, L0, adds, group, shared=False):
    """General greedy key selection from sink + window, k = sum(adds) keys per query.
    For each sweep s (adding adds[s] keys), walk through the sparse layers `group` at a time: measure G once with the
    current masks, then each layer in the group adds its adds[s] best keys by -G.
      group = all layers  -> recursion over tokens only (each round changes every layer at once)
      len(adds) = 1       -> recursion over layers only
    shared=True: one mask for all layers, G summed over layers (label A style; `group` ignored).
    Returns (final KL per token, number of forward+backward passes)."""
    nL = lm.n_layers - L0
    if shared:
        keep = tr.base.clone()
        for n in adds:
            G, _ = gate_gradients(lm, tr, L0, [keep] * nL)
            keep = keep_from_order(keep, top_keys(-sum(G), tr.cand & ~keep, n), n); del G
        return eval_kl(lm, tr, L0, keeps=[keep] * nL), len(adds)
    keeps, passes = [tr.base.clone() for _ in range(nL)], 0
    for n in adds:
        for g0 in range(0, nL, group):
            G, _ = gate_gradients(lm, tr, L0, keeps); passes += 1
            for j in range(g0, min(g0 + group, nL)):
                keeps[j] = keep_from_order(keeps[j], top_keys(-G[j], tr.cand & ~keeps[j], n), n)
            del G
    return eval_kl(lm, tr, L0, keeps=keeps), passes
