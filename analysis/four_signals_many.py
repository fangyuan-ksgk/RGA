"""Repeat analysis/four_signals.py over many random toys: how often is each method right?  Usage: python analysis/four_signals_many.py [N]
sign = share of keys whose push has the right sign (up if the key truly helps); top-k = share of the method's k target keys that are in
the k truly most helpful keys (true single-key effect); KL = loss after attending to the method's k target keys instead."""
import sys, os, math, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import four_signals as f

def new_toy(seed):
    torch.manual_seed(seed); H, n, d, D, vo = f.H, f.n, f.d, f.D, f.vocab
    f.q, f.K, f.V = torch.randn(H, d) * 1.5, torch.randn(H, n, d), torch.randn(H, n, d)
    f.Wo, f.U = torch.randn(H, d, D) / math.sqrt(d), torch.randn(D, vo) / math.sqrt(D)
    f.z = torch.einsum("hd,hnd->hn", f.q, f.K) / math.sqrt(d); f.LOGP_FULL = f.logp(f.head_out(f.z.softmax(-1)))
    return torch.randn(n) * 1.5

def G_bounded(s):
    """RGA with the exact change of o for one key: added p~/(1+p~), dropped p/(1-p), instead of p~."""
    keep = f.topk_mask(s); o = f.head_out(f.masked(keep).softmax(-1)).requires_grad_(); dO, = torch.autograd.grad(f.KL(o), o)
    p = (f.z - f.masked(keep).logsumexp(-1, keepdim=True)).exp().double()
    c = torch.where(keep, p / (1 - p).clamp_min(1e-9), p / (1 + p)).float()
    return (c * torch.einsum("hd,hnd->hn", dO, f.V - o[:, None])).sum(0).detach()

if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
    R = {}
    def add(name, v): R.setdefault(name, []).append(float(v))
    for seed in [None] + list(range(1, N + 1)):
        s0 = torch.randn(0) if seed is None else new_toy(seed)
        if seed is None: s0 = new_toy(0)          # seed 0 = the toy printed by four_signals.py
        keep = f.topk_mask(s0); true = f.true_effect(keep); help_ = true < 0; best = f.topk_mask(-true)
        s = s0.clone().requires_grad_(); l, G = f.rga(s); pr = -torch.autograd.grad(l, s)[0]
        s = s0.clone().requires_grad_(); ps = -torch.autograd.grad(f.sparda(s), s)[0]
        att = f.z.softmax(-1).mean(0); Gb = G_bounded(s0)
        if seed is None:
            print("printed toy: right-sign keys of", f.n, "| RGA push", int(((pr > 0) == help_).sum()), "| SparDA push", int(((ps > 0) == help_).sum()), "\n"); continue
        for nm, p in (("RGA", pr), ("SparDA", ps)):
            add(nm + " push sign, all keys", ((p > 0) == help_).float().mean()); add(nm + " push sign, unselected", ((p > 0) == help_)[~keep].float().mean())
        add("always 'helps' sign, all keys", help_.float().mean())
        for nm, v in (("RGA", -G), ("SparDA", att), ("LaProx", f.laprox()), ("RGA-bounded", Gb.neg())):
            m = f.topk_mask(v); add(nm + " top-k", (m & best).sum() / f.k); add(nm + " KL", f.KL(f.head_out(f.masked(m).softmax(-1))))
        add("start KL", f.KL(f.head_out(f.masked(keep).softmax(-1))))
    for nm, v in sorted(R.items(), key=lambda t: t[0].split(" ", 1)[1]):
        v = torch.tensor(v); print(f"{nm:34} {v.mean():.4f} +- {v.std() / len(v) ** .5:.4f}")
