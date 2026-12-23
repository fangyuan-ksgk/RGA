"""Interaction test + LookThere-style mask search (user 2026-12-22: "try them, LookThere is a good pick"). Analysis only, no
training. Teacher-forced on held-out traces (closed full-attention outputs of the APIGen TEST items; checkpoints trained on train items).

Start state S: a checkpoint's own top-K keys at every sparse layer (what online phase 2 sees). One backward there gives the gate
gradient G_j[t,s]. RGA's online target is T_j = top-K of -G_j. Going S -> T swaps |T-S| = |S-T| keys per row; pairs are ordered by
rank (best added with worst removed), so "m" = swap only the first m pairs per row and layer (key budget unchanged).

A) First-order prediction vs measurement. pred(m) = sum_added G - sum_removed G (over all layers and rows), actual(m) =
   KL(S after m swaps) - KL(S), both per predicted token.
B) Measured non-additivity (no first-order assumption), at the full swap m = K:
   keys:   actual(even-ranked pairs) + actual(odd-ranked pairs)  vs  actual(all pairs)
   layers: actual(layers 2-8 only) + actual(9-20 only) + actual(21+ only)  vs  actual(all layers)
   Caveat (agy): the key split swaps in all layers at once, so it mixes within-row, cross-row and cross-layer effects.
C) Set search judged by the real KL (LookThere: sample masks, score each one by the task loss):
   prop    masks {S, m = 1, 2, 4, .., K swaps}: for each generated row take the mask with the lowest KL at that row
   gumbel  masks {S, Gumbel-top-K samples on the indexer's scores (Plackett-Luce), one per temperature, 0.05 .. 1 geometric, as
           many as prop has (agy: equal candidate counts; one temperature could simply be too hot)}: same per-row choice
   A row's KL also depends on the other rows' masks, so the per-row winners are assembled into ONE mask and its KL is measured in
   a new pass (prop_best / gumbel_best). This measures how good a TARGET mask the search finds on this trace; it is not an
   unbiased held-out gain (agy: the choice used the same trace's KL). Prompt rows have no KL of
   their own: they use the candidate with the lowest total KL. *_single = the best single candidate for the whole trace (a minimum
   over candidates including S, so <= S by construction; prop_best / gumbel_best are not).
Output: one json line per (trace, ckpt, K). Summary: analysis/interaction_summary.py."""
import argparse, glob, json, os, sys, time
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rga2.model import FrozenLM
from rga2.sparse import Trace, sparse_forward, keep_from_order, top_keys, gate_gradients
from rga2.indexer import load_indexers

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--traces", required=True); ap.add_argument("--ckpts", required=True)
ap.add_argument("--ks", default="16,64"); ap.add_argument("--L0", type=int, default=2); ap.add_argument("--W", type=int, default=64)
ap.add_argument("--key_layer", type=int, default=26); ap.add_argument("--max_len", type=int, default=8192)
ap.add_argument("--limit", type=int, default=10 ** 9); ap.add_argument("--out", required=True)
a = ap.parse_args()
lm = FrozenLM(a.model); nL = lm.n_layers - a.L0
CK = {n: load_indexers(p)[1] for n, p in (s.split("=", 1) for s in a.ckpts.split(","))}
GROUPS = {"L2_8": range(2, 9), "L9_20": range(9, 21), "L21p": range(21, lm.n_layers)}


@torch.no_grad()
def row_kl(tr, **kw):
    """KL(full || sparse) at every predicted position P .. T-2 -> [n_pred]; also the masks used."""
    x, used, _ = sparse_forward(lm, tr, a.L0, **kw); out = []
    for c in range(tr.P, tr.T - 1, 512):
        e = min(c + 512, tr.T - 1); lf = tr.logp_full[c - tr.P:e - tr.P]
        out.append((lf.exp() * (lf - F.log_softmax(lm.head(x[:, c:e])[0], -1))).sum(-1).float())
    return torch.cat(out), used


def scatter(idx, T):
    """[T, n] key indices (-1 = none) -> [T, T] bool."""
    m = torch.zeros(T, T, dtype=torch.bool, device=idx.device); ok = idx >= 0
    r = torch.arange(T, device=idx.device)[:, None].expand_as(idx); m[r[ok], idx[ok]] = True
    return m


files = sorted(glob.glob(f"{a.traces}/*.pt"))[:a.limit]; ks = [int(k) for k in a.ks.split(",")]
done = {(r["trace"], r["ck"], r["k"]) for r in map(json.loads, open(a.out))} if os.path.exists(a.out) else set()
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
for fi, fn in enumerate(files):
    name = os.path.basename(fn)
    if all((name, c, k) in done for c in CK for k in ks): continue
    ex = torch.load(fn, weights_only=False); ids = ex["ids"][:a.max_len].cuda()
    if len(ids) - ex["P_prompt"] < 2 * a.W: continue
    tr = Trace(lm, ids, ex["P_prompt"], a.W, a.L0, a.key_layer); T = tr.T
    for cn, nets in CK.items():
        for k in ks:
            if (name, cn, k) in done: continue
            t0 = time.time(); torch.manual_seed(1000 * fi + k)
            r0, S = row_kl(tr, indexers=nets, K=k); base = float(r0.mean())
            G, klg = gate_gradients(lm, tr, a.L0, S)
            assert all(torch.isfinite(g).all() for g in G), (name, cn, k, "non-finite gate gradient")
            add, rem = [], []                                     # per layer: [T, k] swap partners, rank-ordered, -1 padded
            for j in range(nL):
                V = -G[j]; Sx = S[j] & ~tr.base; Tx = scatter(top_keys(V, tr.cand, k), T)
                ad, rm = top_keys(V, Tx & ~Sx, k), top_keys(-V, Sx & ~Tx, k)
                assert ((ad >= 0) == (rm >= 0)).all()             # equal numbers added and removed in every row
                add.append(ad); rem.append(rm)

            def swap(j, cols):                                    # S_j with the pairs in rank columns `cols` swapped
                return (S[j] & ~scatter(rem[j][:, cols], T)) | scatter(add[j][:, cols], T)

            def pred(cols, layers=range(nL)):
                tot = 0.
                for j in layers:
                    for idx, sg in ((add[j][:, cols], 1.), (rem[j][:, cols], -1.)):
                        tot += sg * float((G[j].gather(1, idx.clamp_min(0)) * (idx >= 0)).double().sum())
                return tot / tr.n_pred

            allc = torch.arange(add[0].shape[1], device="cuda")
            ms = [m for m in (1, 2, 4, 8, 16, 32, 64, 128) if m < k] + [k]
            rec = dict(trace=name, ck=cn, k=k, T=T, P=tr.P, n_pred=tr.n_pred, own=base, own_grad_pass=klg,
                       n_swapped=sum(int((x >= 0).sum()) for x in add) / max(1, nL * int(tr.cand.any(-1).sum())), A={}, B={})
            rows = [r0]
            for m in ms:
                r, _ = row_kl(tr, keeps=[swap(j, allc[:m]) for j in range(nL)]); rows.append(r)
                rec["A"][m] = [pred(allc[:m]), float(r.mean()) - base]
            full = rec["A"][k][1]
            for nme, cols in (("even", allc[0::2]), ("odd", allc[1::2])):
                r, _ = row_kl(tr, keeps=[swap(j, cols) for j in range(nL)]); rec["B"][nme] = [pred(cols), float(r.mean()) - base]
            for nme, rg in GROUPS.items():
                js = {li - a.L0 for li in rg}
                r, _ = row_kl(tr, keeps=[swap(j, allc) if j in js else S[j] for j in range(nL)]); rec["B"][nme] = [pred(allc, js), float(r.mean()) - base]
            rec["B"]["all"] = [rec["A"][k][0], full]

            def assemble(R, mask_of):
                """R [n_cand, n_pred]; mask_of(i, j) -> candidate i's mask at layer j. KL of the per-row winners, one new pass."""
                tot = R.mean(1); ch = torch.full((T,), int(tot.argmin()), device="cuda"); ch[tr.P:T - 1] = R.argmin(0)
                keeps = []
                for j in range(nL):
                    K_ = S[j].clone()
                    for i in range(1, len(R)):
                        w = ch == i
                        if w.any(): K_[w] = mask_of(i, j)[w]
                    keeps.append(K_)
                r, _ = row_kl(tr, keeps=keeps)
                return dict(best=float(r.mean()), single=float(tot.min()), cands=[float(v) for v in tot],
                            promised=float(R.min(0).values.mean()), chosen=torch.bincount(ch[tr.P:T - 1], minlength=len(R)).tolist())

            rec["prop"] = assemble(torch.stack(rows), lambda i, j: swap(j, allc[:ms[i - 1]]))
            del G
            GR, GM = [r0], [S]; temps = [0.05 * 20 ** (i / (len(ms) - 1)) for i in range(len(ms))]; rec["temps"] = temps; rec["gumbel_changed"] = []
            nrow = max(1, nL * int(tr.cand.any(-1).sum()))
            for tau in temps:
                gum = lambda j, s: keep_from_order(tr.base, top_keys(s - tau * torch.empty_like(s).exponential_().clamp_min(1e-20).log(), tr.cand, k), k)
                r, u = row_kl(tr, indexers=nets, K=k, select=gum); GR.append(r); GM.append(u); rec["gumbel_changed"].append(sum(int((u[j] & ~S[j]).sum()) for j in range(nL)) / nrow)
            rec["gumbel"] = assemble(torch.stack(GR), lambda i, j: GM[i][j])
            del GM, S, add, rem; torch.cuda.empty_cache()
            with open(a.out, "a") as f: f.write(json.dumps(rec) + "\n")
            print(name, cn, f"k={k} T={T} own {base:.4f} rga_full {base + full:.4f} prop_best {rec['prop']['best']:.4f} gumbel_best {rec['gumbel']['best']:.4f}",
                  f"pred/actual@k {rec['A'][k][0]:.4f}/{full:.4f} {time.time() - t0:.0f}s", flush=True)
