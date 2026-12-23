"""Plan step 2: which selection target is better, before any indexer is trained.
Teacher-forced on phase-1 validation traces: every sparse layer (L0..) attends to sink + window W + k keys chosen by a selector;
report KL(full || sparse) per predicted token and agreement of the sparse argmax with the dense model's argmax.
Selectors:
  rga     RGA label order (offline greedy gate-gradient, one shared order for all layers)          needs --rga_labels
  attn    attention-mass oracle: per layer, the layer's own attention probabilities from the CURRENT sparse state,
          summed over heads (DSA's target used directly as the selector)
  quest   Quest page bounds (page --page tokens), per layer from the current state, summed over heads. Page bounds use all
          keys of the page (the one page straddling the query can include a few future keys in its bound; selection is
          still restricted to valid keys)
  window  the k most recent keys before the window
  random  uniform random valid keys (seeded per trace)
W defaults to the RGA labels' W, so the RGA order covers the same candidate set as the other selectors.
  ~/venv35/bin/python -m protocol.oracle_compare --model Qwen/Qwen3-4B --traces protocol/data/p1_traces_4b/val \
      --rga_labels protocol/data/p1_labels_4b/val --ks 64,128 --out protocol/results/oracle_4b.jsonl"""
import argparse, glob, json, os, sys, time, math
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rga2.model import FrozenLM
from rga2.sparse import Trace, sparse_forward, keep_from_order

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--traces", required=True); ap.add_argument("--rga_labels")
ap.add_argument("--ks", default="64,128"); ap.add_argument("--W", type=int); ap.add_argument("--L0", type=int, default=2)
ap.add_argument("--key_layer", type=int, default=26); ap.add_argument("--max_len", type=int, default=4096)
ap.add_argument("--page", type=int, default=4); ap.add_argument("--selectors", default="rga,attn,quest,window,random")
ap.add_argument("--limit", type=int, default=10 ** 9); ap.add_argument("--out", required=True)
a = ap.parse_args()
lm = FrozenLM(a.model)


class AttnSel:
    def __init__(s, li): s.li = li
    def score(s, r, x, pos):
        q, k, _ = lm.qkv(s.li, x[None].to(lm_dtype), tr.cos, tr.sin); Hk = k.shape[1]; rep = q.shape[1] // Hk; T = x.shape[0]
        out = torch.empty(T, T, device="cuda"); kf = k[0].float()
        for c in range(0, T, 256):
            rr = pos[c:c + 256]; qg = q[0][:, rr].float().view(Hk, rep, len(rr), lm.D)
            at = torch.einsum("gqtd,gsd->gqts", qg, kf) / math.sqrt(lm.D)
            out[rr] = at.masked_fill(pos[None, None, None] > rr[None, None, :, None], float("-inf")).softmax(-1).sum((0, 1))
        return out


class QuestSel:
    def __init__(s, li): s.li = li
    def score(s, r, x, pos):
        q, k, _ = lm.qkv(s.li, x[None].to(lm_dtype), tr.cos, tr.sin); Hk = k.shape[1]; rep = q.shape[1] // Hk; T = x.shape[0]
        P = a.page; NP = (T + P - 1) // P; kp = F.pad(k[0].float(), (0, 0, 0, NP * P - T)).view(Hk, NP, P, lm.D)
        valid = F.pad(torch.ones(T, device="cuda"), (0, NP * P - T)).view(NP, P).bool()[None, :, :, None]
        kmax = kp.masked_fill(~valid, -1e30).amax(2); kmin = kp.masked_fill(~valid, 1e30).amin(2)    # [Hk, NP, D]
        qf = q[0].float().view(Hk, rep, T, lm.D)
        ps = (torch.einsum("grtd,gpd->tp", qf.clamp_min(0), kmax) + torch.einsum("grtd,gpd->tp", qf.clamp_max(0), kmin))  # [T, NP] upper bound of q.k
        return ps.repeat_interleave(P, 1)[:, :T]


class WindowSel:
    def score(s, r, x, pos): return pos[None].float().expand(x.shape[0], -1)


class RandSel:
    def __init__(s, g): s.g = g
    def score(s, r, x, pos): return torch.rand(x.shape[0], x.shape[0], device="cuda", generator=s.g)


@torch.no_grad()
def measure(x):
    kl, agree, n = 0., 0, 0
    for c in range(tr.P, tr.T - 1, 512):
        e = min(c + 512, tr.T - 1); lf = tr.logp_full[c - tr.P:e - tr.P]; ls = F.log_softmax(lm.head(x[:, c:e])[0], -1)
        kl += float((lf.exp() * (lf - ls)).sum()); agree += int((lf.argmax(-1) == ls.argmax(-1)).sum()); n += e - c
    return kl / n, agree / n


lm_dtype = next(lm.hf.parameters()).dtype
files = sorted(glob.glob(f"{a.traces}/*.pt"))[:a.limit]
done = {json.loads(l)["trace"] for l in open(a.out)} if os.path.exists(a.out) else set()
sels = a.selectors.split(","); ks = [int(k) for k in a.ks.split(",")]
nL = lm.n_layers - a.L0
for fn in files:
    name = os.path.basename(fn)
    if name in done: continue
    ex = torch.load(fn, weights_only=False); ids = ex["ids"][:a.max_len].cuda()
    lab = torch.load(f"{a.rga_labels}/{name}", weights_only=False) if a.rga_labels and os.path.exists(f"{a.rga_labels}/{name}") else None
    W = a.W or (lab["W"] if lab else 64)
    if len(ids) - ex["P_prompt"] < 2 * W: continue
    t0 = time.time(); tr = Trace(lm, ids, ex["P_prompt"], W, a.L0, a.key_layer); res = {}
    for k in ks:
        for sname in sels:
            if sname == "rga":
                if lab is None: continue
                keeps = [keep_from_order(tr.base, lab["rga"].cuda().long(), k)] * nL
                x, _, _ = sparse_forward(lm, tr, a.L0, keeps=keeps)
            else:
                g = torch.Generator(device="cuda"); g.manual_seed(hash(name) % 2 ** 31)
                mk = {"attn": lambda li: AttnSel(li), "quest": lambda li: QuestSel(li), "window": lambda li: WindowSel(), "random": lambda li: RandSel(g)}[sname]
                x, _, _ = sparse_forward(lm, tr, a.L0, indexers=[mk(li) for li in range(a.L0, lm.n_layers)], K=k)
            kl, ag = measure(x); res[f"{sname}@{k}"] = dict(kl=round(kl, 5), agree=round(ag, 5))
            del x; torch.cuda.empty_cache()
    with open(a.out, "a") as f: f.write(json.dumps(dict(trace=name, dataset=ex.get("dataset"), T=tr.T, P=tr.P, W=W, n_pred=tr.n_pred, res=res)) + "\n")
    print(name, f"T={tr.T}", " ".join(f"{k}:{v['kl']:.3f}/{v['agree']:.3f}" for k, v in res.items()), f"{time.time() - t0:.0f}s", flush=True)
