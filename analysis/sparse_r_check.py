"""agy's check 1 (2026-12-03): does the RGA indexers' teacher-forced KL lead over DSA on LCB survive when the indexers' deep state r
comes from the sparse model itself (as at decode time) instead of the dense model? Same 20 LCB traces as indexer_error_4b_lcb.
Like rga2.sparse.eval_kl_sparse_r, but ALL rows (prompt included) get the sparse r, because eval_sparse.py prefills sparsely too.
Pass 1 = dense r (= indexer_error.py's KL); pass p>1 = r taken from the previous sparse pass (fixed-point iteration toward
decode-time r). Prints mean KL per selector per pass and k."""
import argparse, glob, json, os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rga2.model import FrozenLM
from rga2.sparse import Trace, sparse_forward, kl_sum
from rga2.indexer import load_indexers
torch.set_grad_enabled(False)
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--traces", required=True)
ap.add_argument("--ckpts", required=True); ap.add_argument("--ks", default="64,128"); ap.add_argument("--passes", type=int, default=3)
ap.add_argument("--W", type=int, default=64); ap.add_argument("--L0", type=int, default=2); ap.add_argument("--key_layer", type=int, default=26)
ap.add_argument("--max_len", type=int, default=8192); ap.add_argument("--out", required=True); a = ap.parse_args()
lm = FrozenLM(a.model); CK = {n: load_indexers(p)[1] for n, p in (s.split("=", 1) for s in a.ckpts.split(","))}
ks = [int(k) for k in a.ks.split(",")]; R = {}
for fn in sorted(glob.glob(f"{a.traces}/*.pt")):
    ex = torch.load(fn, weights_only=False); ids = ex["ids"][:a.max_len].cuda()
    tr = Trace(lm, ids, ex["P_prompt"], a.W, a.L0, a.key_layer); r_dense = tr.r; rec = dict(trace=os.path.basename(fn), T=tr.T)
    for k in ks:
        for n, nets in CK.items():
            kls = []
            for p in range(a.passes):
                x, _, _ = sparse_forward(lm, tr, a.L0, indexers=nets, K=k); kls.append(float(kl_sum(lm, x, tr, grad=False)) / tr.n_pred)
                tr.r = tr.r_sparse.clone(); del x
            tr.r = r_dense; rec[f"{n}@{k}"] = kls; R.setdefault(f"{n}@{k}", []).append(kls)
    with open(a.out, "a") as f: f.write(json.dumps(rec) + "\n")
    print(rec["trace"], " ".join(f"{key}:{'/'.join(f'{v:.4f}' for v in val)}" for key, val in rec.items() if "@" in key), flush=True)
print("\nmean KL per pass (pass 1 = dense r):")
for key, L in R.items(): print(f"  {key:10} " + " ".join(f"{sum(l[p] for l in L) / len(L):.4f}" for p in range(a.passes)))
