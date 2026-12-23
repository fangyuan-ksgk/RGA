"""NESS test (user 2026-12-21: "Necessary Element of a Sufficient Set" -- 'or' (redundant) causes are invisible to single-key
counterfactuals; 'and' (conjunctive) causes need joint tests). Analysis only, no training. Teacher-forced, on the traces that
already have offline RGA labels (analysis/indexer_error.py setup: sink + W + k keys at every sparse layer, L0 = 2).

Part 1 -- substitutes ('or'). For each trained checkpoint and each sparse layer, the offline-RGA keys R (first k of the label
  order, shared by all layers) that the indexer does NOT pick (missed = R minus I, generated rows only). A missed key s at query t
  has a token substitute if the indexer picked another key s' (in I[t]) with the same token id. Chance level: the probability
  that a random set of |I[t]| candidates of row t contains another occurrence of that token (hypergeometric, from the number of
  other occurrences among row t's candidates). Substitute rate >> chance = the indexer picks other copies of what RGA picked.
Part 2 -- alternative sufficient sets ('or', functional). S1 = offline RGA's first k keys (the label). Ban S1 (remove it from the
  candidates) and rerun offline RGA from sink + window with the same schedule prefix -> S2; ban S1+S2 -> S3. Compare KL(full||sparse)
  of base (sink + window only), S1, S2, S3 (same keys per layer). KL(S2) ~ KL(S1) << KL(base) = a second, disjoint sufficient set.
  Also: share of S2 keys whose token occurs in S1 of the same row (duplicate copies).
Part 3 -- emergent keys ('and'). Round-0 gate gradient G0 (at sink + window, summed over layers): a key of S1 is 'emergent' if it
  is NOT in the top-k of -G0 for its row, i.e. it became useful only after other keys were added (joint, not single-key, effect;
  a one-shot single-counterfactual selection at the same budget would not pick it). Reported: emergent share of S1, and each
  checkpoint's recall of emergent vs standalone S1 keys (pooled over layers and rows). Caveat: 'emergent' is conditional, not
  strictly 'and' -- a key can also be outranked at round 0 by redundant copies that later lose their value ('or'). Cleaner subset:
  S1 keys with -G0 <= 0 (adding the key alone to sink + window does not lower KL to first order), reported as S1_alone_useless.
Output: one json line per (trace, k). Summary: analysis/ness_summary.py.
Usage: python analysis/ness_test.py --model Qwen/Qwen3-4B --traces analysis/apigen4b/traces --rga_labels analysis/apigen4b/labels
         --dataset apigen --ks 32,64 --ckpts RRA=...,DDA=... --out analysis/ness_4b_apigen.jsonl"""
import argparse, glob, json, os, sys, time, math
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rga2.model import FrozenLM
from rga2.sparse import Trace, sparse_forward, keep_from_order, top_keys, gate_gradients, eval_kl
from rga2.indexer import load_indexers

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--traces", required=True); ap.add_argument("--rga_labels", required=True)
ap.add_argument("--dataset", required=True); ap.add_argument("--ks", default="32,64"); ap.add_argument("--L0", type=int, default=2)
ap.add_argument("--key_layer", type=int, default=26); ap.add_argument("--max_len", type=int, default=8192)
ap.add_argument("--ckpts", required=True); ap.add_argument("--limit", type=int, default=10 ** 9); ap.add_argument("--out", required=True)
a = ap.parse_args()
lm = FrozenLM(a.model); nL = lm.n_layers - a.L0
CK = {n: load_indexers(p)[1] for n, p in (s.split("=", 1) for s in a.ckpts.split(","))}
SCHED = [4] * 8 + [8] * 4 + [16] * 4                      # = rga2.labels.SCHEDULE


def prefix(k):
    out, s = [], 0
    for n in SCHED:
        if s >= k: break
        out.append(min(n, k - s)); s += out[-1]
    return out


def rga_banned(tr, banned, k):
    """offline RGA (rga2.labels.offline_rga, schedule prefix summing to k) with `banned` keys removed from the candidates."""
    keep = tr.base.clone(); picks = []
    for n_add in prefix(k):
        G, _ = gate_gradients(lm, tr, a.L0, [keep] * nL)
        sel = top_keys(-sum(G), tr.cand & ~keep & ~banned, n_add); del G
        keep = keep_from_order(keep, sel, n_add); picks.append(sel)
    return torch.cat(picks, 1)


def idx_of(mask_extra, k):
    """[T,T] bool (extra keys only) -> [T,k] indices, -1 padded."""
    v, i = mask_extra.float().topk(k, -1)
    return torch.where(v > 0, i, torch.full_like(i, -1))


def substitutes(Ridx, Iidx, ids, rows, W):
    """missed R keys, their token-substitute flag and chance probability, pooled over `rows`."""
    R, I = Ridx[rows], Iidx[rows]; t = rows[:, None]
    inI = ((R[:, :, None] == I[:, None, :]) & (R[:, :, None] >= 0)).any(-1)
    missed = (R >= 0) & ~inI
    tokR, tokI = ids[R.clamp_min(0)], ids[I.clamp_min(0)]
    sub = ((tokR[:, :, None] == tokI[:, None, :]) & (I[:, None, :] >= 0)).any(-1) & missed
    # chance: other occurrences of tokR among row t's candidates (positions 1 .. t-W), |I[t]| keys drawn at random
    T = len(ids); pos = torch.arange(1, T, device=ids.device); key = ids[1:].long() * (T + 1) + pos; key, _ = key.sort()
    lim = (t - W).clamp_min(0).expand_as(R)
    base = tokR.long() * (T + 1)
    n_same = (torch.searchsorted(key, base + lim, right=True) - torch.searchsorted(key, base + 1)) - 1   # minus s itself
    N = lim.float(); kI = (I >= 0).sum(-1, keepdim=True).float().expand_as(R); n = n_same.clamp_min(0).float()
    lc = lambda x, y: torch.lgamma(x + 1) - torch.lgamma(y + 1) - torch.lgamma((x - y).clamp_min(0) + 1)
    N1 = (N - 1).clamp_min(0)   # agy: given s is missed, I is drawn from the N - 1 other candidates
    p_none = torch.where(N1 - n >= kI, (lc(N1 - n, kI) - lc(N1, kI)).exp(), torch.zeros_like(N1))
    chance = (1 - p_none)
    return int(missed.sum()), int(sub.sum()), float(chance[missed].sum()), int((missed & (n_same > 0)).sum())


files = sorted(glob.glob(f"{a.traces}/*.pt"))
done = {(json.loads(l)["trace"], json.loads(l)["k"]) for l in open(a.out)} if os.path.exists(a.out) else set()
ks = [int(k) for k in a.ks.split(",")]; ntr = 0
for fn in files:
    if ntr >= a.limit: break
    ex = torch.load(fn, weights_only=False)
    if ex.get("dataset") != a.dataset: continue
    name = os.path.basename(fn); lp = f"{a.rga_labels}/{name}"
    if not os.path.exists(lp): continue
    ntr += 1
    if all((name, k) in done for k in ks): continue
    lab = torch.load(lp, weights_only=False); W = lab["W"]; T = min(lab["T"], a.max_len); ids = ex["ids"][:T].cuda()
    t0 = time.time(); tr = Trace(lm, ids, ex["P_prompt"], W, a.L0, a.key_layer)
    rows = torch.arange(tr.P, tr.T, device="cuda"); rows = rows[tr.cand[rows].any(-1)]
    order = lab["rga"][:tr.T].cuda().long()
    G0, kl_base = gate_gradients(lm, tr, a.L0, [tr.base] * nL); G0 = -sum(G0)
    for k in ks:
        if (name, k) in done: continue
        rec = dict(trace=name, k=k, T=tr.T, P=tr.P, W=W, n_rows=len(rows))
        S1 = keep_from_order(tr.base, order, k) & ~tr.base
        S2 = keep_from_order(tr.base, rga_banned(tr, S1, k), k) & ~tr.base
        S3 = keep_from_order(tr.base, rga_banned(tr, S1 | S2, k), k) & ~tr.base
        rec["kl"] = dict(base=kl_base, S1=eval_kl(lm, tr, a.L0, keeps=[S1 | tr.base] * nL),
                         S2=eval_kl(lm, tr, a.L0, keeps=[S2 | tr.base] * nL), S3=eval_kl(lm, tr, a.L0, keeps=[S3 | tr.base] * nL))
        # S2 keys whose token also occurs in S1 (same row)
        i1, i2 = idx_of(S1, k)[rows], idx_of(S2, k)[rows]
        dup = ((ids[i2.clamp_min(0)][:, :, None] == ids[i1.clamp_min(0)][:, None, :]) & (i1[:, None, :] >= 0)).any(-1) & (i2 >= 0)
        rec["S2_dup_of_S1"] = [int(dup.sum()), int((i2 >= 0).sum())]
        # emergent S1 keys: not in the round-0 top-k of -G0
        top0 = keep_from_order(torch.zeros_like(tr.base), top_keys(G0, tr.cand, k), k)
        emerg = S1 & ~top0; stand = S1 & top0
        rec["S1_emergent"] = [int(emerg[rows].sum()), int(S1[rows].sum())]
        rec["S1_alone_useless"] = int((S1 & (G0 <= 0))[rows].sum())   # first-order: adding the key alone (to sink + window) does not lower KL
        Ridx = idx_of(S1, k); rec["ck"] = {}
        for cn, nets in CK.items():
            with torch.no_grad(): x, used, _ = sparse_forward(lm, tr, a.L0, indexers=nets, K=k)   # agy: no autograd graphs
            del x
            m = s_ = ch = ms = 0; re = rs = 0
            for j in range(nL):
                I = used[j] & ~tr.base
                a1, b1, c1, d1 = substitutes(Ridx, idx_of(I, k), ids, rows, W); m += a1; s_ += b1; ch += c1; ms += d1
                re += int((I & emerg)[rows].sum()); rs += int((I & stand)[rows].sum())
            rec["ck"][cn] = dict(missed=m, substituted=s_, chance=ch, missed_with_other_copy=ms,
                                 recall_emergent=re / max(1, nL * rec["S1_emergent"][0]),
                                 recall_standalone=rs / max(1, nL * (rec["S1_emergent"][1] - rec["S1_emergent"][0])))
            del used; torch.cuda.empty_cache()
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "a") as f: f.write(json.dumps(rec) + "\n")
        print(name, f"k={k} T={tr.T}", {n: round(v, 4) for n, v in rec["kl"].items()}, "dup", rec["S2_dup_of_S1"], "emergent", rec["S1_emergent"],
              {c: f"sub {v['substituted']}/{v['missed']} chance {v['chance']:.0f}" for c, v in rec["ck"].items()}, f"{time.time() - t0:.0f}s", flush=True)
    del G0; torch.cuda.empty_cache()
