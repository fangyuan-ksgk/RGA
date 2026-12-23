"""Indexer error vs offline selection on code (user request 2026-12-03). Teacher-forced on held-out phase-1 val traces
(dataset == "code"), with offline RGA labels (protocol/data/p1_labels_{m}/val, same traces; W = the labels' W = 64).
Selectors, each with sink + W + k keys at every sparse layer (L0..), k in --ks:
  rga   offline RGA order (one order per trace, shared by all layers)            [the offline "oracle"]
  attn  attention-mass oracle, per layer, from the current sparse state           [DSA's target used directly]
  <name>=<ckpt>  a trained indexer checkpoint (per-layer indexers)
Per selector: KL(full || sparse) per predicted token and argmax agreement (as protocol/oracle_compare.py).
Per trained indexer, per layer, over generated rows (query position >= P), comparing its selected keys I (beyond sink+window)
with offline RGA's selected keys R (same k):
  recall_rga  = |I & R| / |R|
  recall_attn = |I & A| / |A|, A = top-k attention mass at that layer computed on the indexer's own state
  missed keys M = R \\ I, described by: share in the prompt, distance bins (query - key), share that attention mass would also
  miss (not in A) -- i.e. how much of what the indexer misses is "low-attention but important" (what only RGA can supply).
The same descriptors are reported for R itself vs A (what offline RGA picks that attention mass does not).
Output: one json line per (trace, k) with everything; summarised by analysis/indexer_error_summary.py."""
import argparse, glob, json, os, sys, time, math
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rga2.model import FrozenLM
from rga2.sparse import Trace, sparse_forward, keep_from_order, top_keys
from rga2.indexer import load_indexers
torch.set_grad_enabled(False)   # agy: indexer weights have requires_grad; no graphs needed here

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--traces", required=True); ap.add_argument("--rga_labels", required=True)
ap.add_argument("--dataset", default="code"); ap.add_argument("--ks", default="64,128"); ap.add_argument("--L0", type=int, default=2)
ap.add_argument("--key_layer", type=int, default=26); ap.add_argument("--max_len", type=int, default=4096)
ap.add_argument("--ckpts", required=True, help="name=path,name=path"); ap.add_argument("--limit", type=int, default=10 ** 9)
ap.add_argument("--out", required=True)
a = ap.parse_args()
lm = FrozenLM(a.model); lm_dtype = next(lm.hf.parameters()).dtype
nL = lm.n_layers - a.L0
CK = {n: load_indexers(p)[1] for n, p in (s.split("=", 1) for s in a.ckpts.split(","))}
for n, nets in CK.items(): assert len(nets) == nL, (n, len(nets), nL)
BINS = [(0, 128), (128, 512), (512, 2048), (2048, 10 ** 9)]


def attn_mass(li, x):
    """[T,T] attention probability of each query on each key at layer li, summed over heads, from hidden state x [1,T,d]."""
    q, k, _ = lm.qkv(li, x.to(lm_dtype), tr.cos, tr.sin); Hk = k.shape[1]; rep = q.shape[1] // Hk; T = x.shape[1]
    out = torch.empty(T, T, device="cuda"); kf = k[0].float(); pos = tr.pos
    for c in range(0, T, 256):
        rr = pos[c:c + 256]; qg = q[0][:, rr].float().view(Hk, rep, len(rr), lm.D)
        at = torch.einsum("gqtd,gsd->gqts", qg, kf) / math.sqrt(lm.D)
        out[rr] = at.masked_fill(pos[None, None, None] > rr[None, None, :, None], float("-inf")).softmax(-1).sum((0, 1))
    return out


class AttnSel:
    def __init__(s, li): s.li = li
    def score(s, r, x, pos): return attn_mass(s.li, x[None])


class Rec:
    """wraps a trained indexer: same scores; also records the state entering the layer (for the attention-mass reference)."""
    def __init__(s, net, j, store): s.net, s.j, s.store = net, j, store
    def score(s, r, x, pos): s.store[s.j] = x; return s.net.score(r, x, pos)


@torch.no_grad()
def measure(x):
    kl, agree, n = 0., 0, 0
    for c in range(tr.P, tr.T - 1, 512):
        e = min(c + 512, tr.T - 1); lf = tr.logp_full[c - tr.P:e - tr.P]; ls = F.log_softmax(lm.head(x[:, c:e])[0], -1)
        kl += float((lf.exp() * (lf - ls)).sum()); agree += int((lf.argmax(-1) == ls.argmax(-1)).sum()); n += e - c
    return kl / n, agree / n


def describe(M, A, rows):
    """M: [T,T] bool set of keys (on generated rows). Returns counts: total, in prompt, by distance bin, not in A."""
    M = M[rows]; n = int(M.sum())
    if n == 0: return dict(n=0)
    q = rows[:, None].expand_as(M)[M]; kk = torch.nonzero(M)[:, 1]; d = q - kk
    out = dict(n=n, prompt=int((kk < tr.P).sum()), not_attn=int((M & ~A[rows]).sum()))
    for lo, hi in BINS: out[f"d{lo}"] = int(((d >= lo) & (d < hi)).sum())
    return out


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
    lab = torch.load(lp, weights_only=False); W = lab["W"]; T = min(lab["T"], a.max_len); ids = ex["ids"][:T].cuda()   # agy: align with labels
    if len(ids) - ex["P_prompt"] < 2 * W: continue
    t0 = time.time(); tr = Trace(lm, ids, ex["P_prompt"], W, a.L0, a.key_layer)
    rows = torch.arange(tr.P, tr.T, device="cuda"); rows = rows[tr.cand[rows].any(-1)]
    for k in ks:
        if (name, k) in done: continue
        rec = dict(trace=name, k=k, T=tr.T, P=tr.P, W=W, n_pred=tr.n_pred, kl={}, layers={})
        assert k <= lab["rga"].shape[1]
        R = keep_from_order(tr.base, lab["rga"][:tr.T].cuda().long(), k) & ~tr.base           # offline RGA's selected keys (all layers)
        x, _, _ = sparse_forward(lm, tr, a.L0, keeps=[R | tr.base] * nL); rec["kl"]["rga"] = measure(x); del x
        x, used_attn, _ = sparse_forward(lm, tr, a.L0, indexers=[AttnSel(li) for li in range(a.L0, lm.n_layers)], K=k); rec["kl"]["attn"] = measure(x); del x
        rec["rga_vs_attn"] = [describe(R, used_attn[j] & ~tr.base, rows) for j in range(nL)]   # agy: oracle vs oracle, from the attn oracle's own state
        del used_attn
        for cn, nets in CK.items():
            store = {}
            x, used, _ = sparse_forward(lm, tr, a.L0, indexers=[Rec(n, j, store) for j, n in enumerate(nets)], K=k); rec["kl"][cn] = measure(x); del x
            per = []
            for j, li in enumerate(range(a.L0, lm.n_layers)):
                I = used[j] & ~tr.base
                Am = attn_mass(li, store[j][None]); A = keep_from_order(tr.base, top_keys(Am, tr.cand, k), k) & ~tr.base; del Am
                nR = int(R[rows].sum()); nA = int(A[rows].sum())
                per.append(dict(recall_rga=int((I & R)[rows].sum()) / max(1, nR), recall_attn=int((I & A)[rows].sum()) / max(1, nA),
                                missed=describe(R & ~I, A, rows)))
            rec["layers"][cn] = per; del used, store
            torch.cuda.empty_cache()
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "a") as f: f.write(json.dumps(rec) + "\n")
        print(name, f"k={k} T={tr.T}", " ".join(f"{n}:{v[0]:.4f}" for n, v in rec["kl"].items()),
              " | recall_rga " + " ".join(f"{n}:{sum(p['recall_rga'] for p in L) / len(L):.3f}" for n, L in rec["layers"].items()), f"{time.time() - t0:.0f}s", flush=True)
