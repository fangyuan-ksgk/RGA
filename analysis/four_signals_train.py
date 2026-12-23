"""Train the free scores s with each method (Adam, 300 steps, lr 0.05) on many random toys; report KL when attending to the final top-k,
next to the best possible k keys (all subsets tried). RGA and SparDA/Dash losses are those of four_signals.py. Usage: ... [N]"""
import sys, os, itertools, torch
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import four_signals as f
from four_signals_many import new_toy
kl = lambda m: float(f.KL(f.head_out(f.masked(m).softmax(-1))))

def one(seed):
    torch.set_num_threads(1); s0 = new_toy(seed); r = {"start": kl(f.topk_mask(s0))}
    subs = [torch.zeros(f.n, dtype=torch.bool).index_fill(0, torch.tensor(c), True) for c in itertools.combinations(range(f.n), f.k)]
    r["best subset"] = min(kl(m) for m in subs)
    for nm, fn in (("RGA", f.rga), ("SparDA", f.sparda), ("Dash", f.dash)):
        s = s0.clone().requires_grad_(); opt = torch.optim.Adam([s], lr=0.05); hist = []
        for t in range(300):
            out = fn(s); l = out[0] if isinstance(out, tuple) else out
            opt.zero_grad(); l.backward(); opt.step()
            if t >= 250: hist.append(kl(f.topk_mask(s.detach())))
        r[nm + " final"] = hist[-1]; r[nm + " mean of last 50 steps"] = sum(hist) / len(hist)
    return r

if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    with Pool(min(16, os.cpu_count())) as p: R = p.map(one, range(1, N + 1), chunksize=5)
    print("toys", N)
    for k in R[0]:
        v = torch.tensor([x[k] for x in R]); print(f"{k:32} {v.mean():.4f} +- {v.std() / N ** .5:.4f}")
    a, b = (torch.tensor([x[m + " final"] for x in R]) for m in ("RGA", "SparDA"))
    print("RGA lower KL than SparDA in", int((a < b - 1e-7).sum()), "| higher in", int((a > b + 1e-7).sum()), "| same in", int(((a - b).abs() <= 1e-7).sum()))
