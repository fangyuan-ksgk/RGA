"""What training signal does each KEY get? RGA vs SparDA vs DashAttention vs LaProx, on one toy attention layer (CPU, 1 s).

One query token, H heads, n earlier tokens. The model (q, K, V, Wo, U) is frozen. An indexer gives each key a score s[i];
only the top-k keys are attended. Question for every method: which way does it push s[i], for selected AND unselected keys?
Simplifications: s is a free vector (not a network), 1 block = 1 token, no sink/window, one layer.
Run: python analysis/four_signals.py"""
import math
import torch
import torch.nn.functional as F

torch.manual_seed(0)
H, n, d, D, vocab, k = 2, 10, 8, 16, 20, 4
q, K, V = torch.randn(H, d) * 1.5, torch.randn(H, n, d), torch.randn(H, n, d)
Wo, U = torch.randn(H, d, D) / math.sqrt(d), torch.randn(D, vocab) / math.sqrt(D)
z = torch.einsum("hd,hnd->hn", q, K) / math.sqrt(d)                 # attention logits [H, n]


def head_out(p): return torch.einsum("hn,hnd->hd", p, V)            # o = sum_i p_i v_i, per head
def logp(o): return F.log_softmax(torch.einsum("hd,hdD->D", o, Wo) @ U, -1)
LOGP_FULL = logp(head_out(z.softmax(-1)))
def KL(o): return (LOGP_FULL.exp() * (LOGP_FULL - logp(o))).sum()   # loss = KL(full attention || sparse attention)
def masked(keep): return z.masked_fill(~keep, float("-inf"))
def topk_mask(s): return torch.zeros(n, dtype=torch.bool).scatter(0, s.topk(k).indices, True)


# ---------------------------------------------------------------------------------------------------------------- 1. RGA
def rga(s):
    """Attend to the indexer's top-k. ONE backward gives dKL/do. Then score EVERY key, attended or not:
    'if key i were added, o would move toward v_i; does that lower the KL?'"""
    keep = topk_mask(s.detach())
    o = head_out(masked(keep).softmax(-1)).requires_grad_()
    dO, = torch.autograd.grad(KL(o), o)                              # [H, d]
    ptilde = (z - masked(keep).logsumexp(-1, keepdim=True)).exp()    # finite for unselected keys too
    G = (ptilde * torch.einsum("hd,hnd->hn", dO, V - o[:, None])).sum(0).detach()   # [n]; G < 0 = key helps
    order = (-G).topk(k).indices                                     # keep only the ranking of -G ...
    target = torch.zeros(n).scatter(0, order, torch.exp(-torch.arange(k) / 16.)); target /= target.sum()
    return -(target * F.log_softmax(s, -1)).sum(), G                 # ... and train s by cross-entropy


# ------------------------------------------------------------------------------------------------------------- 2. SparDA
def sparda(s):
    """Target = attention scores of the frozen model over ALL keys. The loss (KL/output) is never looked at.
    Keys outside the target's top-k are merged into one 'rest' entry."""
    p_tgt, p_pred = z.softmax(-1).mean(0), s.softmax(-1)
    top = topk_mask(p_tgt)
    merge = lambda p: torch.cat([p[top], p[~top].sum()[None]])
    return (merge(p_tgt) * (merge(p_tgt).log() - merge(p_pred).log())).sum()


# ------------------------------------------------------------------------------------------------------ 3. DashAttention
def entmax15(s):
    """like softmax, but low scores become EXACTLY 0: p = max(s/2 - tau, 0)^2 with tau chosen so that sum p = 1."""
    x, r = (s / 2).sort(descending=True).values, torch.arange(1, n + 1)
    mean, mean2 = x.cumsum(0) / r, (x ** 2).cumsum(0) / r
    tau = mean - ((1 / r - (mean2 - mean ** 2)).clamp_min(0)).sqrt()
    return (s / 2 - tau[(tau <= x).sum() - 1]).clamp_min(0) ** 2


def dash(s, gamma=0.5, sigma=1.):
    """No top-k and no target: entmax weight w both selects (w > 0) and biases the attention logits, so the real loss
    backpropagates into s. But w_i = 0 is a flat region: an unselected key gets zero gradient."""
    w = entmax15(gamma * s); on = w > 0            # gamma controls how many keys survive
    logw = torch.where(on, w, torch.ones_like(w)).log()
    bias = (logw - logw[on].mean()) / sigma
    return KL(head_out((z + bias).masked_fill(~on, float("-inf")).softmax(-1))), on


# ------------------------------------------------------------------------------------------------------------- 4. LaProx
def laprox():
    """No training at all: a formula that ranks keys (used to evict KV cache). Size of attention x size of projected value,
    computed under full attention. Always >= 0: it says how BIG a key's contribution is, not whether it HELPS.
    (The paper scores each head's key separately, over a window of recent queries; here 1 query, heads summed.)"""
    return (z.softmax(-1) * torch.einsum("hnd,hdD->hnD", V, Wo).norm(dim=-1)).sum(0)


# ------------------------------------------------------------------------------------------------------------ ground truth
def true_effect(keep):
    """really flip each key (add it if absent, drop it if present): KL with the key minus KL without. < 0 = key helps."""
    out = []
    for i in range(n):
        a, b = keep.clone(), keep.clone(); a[i], b[i] = True, False
        out.append(KL(head_out(masked(a).softmax(-1))) - KL(head_out(masked(b).softmax(-1))))
    return torch.stack(out)


if __name__ == "__main__":
    s0 = torch.randn(n) * 1.5                                        # an untrained indexer's scores
    def push(loss_fn):                                               # -dLoss/ds: > 0 means "raise this key's score"
        s = s0.clone().requires_grad_(); out = loss_fn(s); loss, aux = out if isinstance(out, tuple) else (out, None)
        return -torch.autograd.grad(loss, s)[0], aux
    keep = topk_mask(s0); p_rga, G = push(rga); p_spa, _ = push(sparda); p_dash, on = push(dash); lap = laprox()
    true = true_effect(keep)
    print("push = -dLoss/ds: + raises the key's score, - lowers it.  true = KL(with key) - KL(without): negative = key helps\n")
    print("key  top-k  true effect    RGA G   RGA push | SparDA push | Dash on  Dash push | LaProx score")
    for i in range(n):
        print(f"{i:3}  {'yes' if keep[i] else ' . ':5}  {true[i]:+11.4f}  {G[i]:+7.4f}  {p_rga[i]:+8.4f} | {p_spa[i]:+11.4f} | "
              f"{'yes' if on[i] else ' . ':7}  {p_dash[i]:+9.4f} | {lap[i]:12.4f}")
