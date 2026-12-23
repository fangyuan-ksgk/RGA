"""OperatorSHAP version of analysis/lt_gradcheck.py: "grpo" arms are replaced by "shap" (rga2.opshap.shap_step); all else, incl. the
training traces, test traces and noise seeds of the test, is the same. Original text:
Is the LookThere (grpo) gradient wrong, or only noisy? No training. K = 16, start = P1R or RRA.
On n_grad TRAINING traces take two independent grpo gradients gA, gB (rga2.lookthere.grpo_step, as trained: M = 4, temp 0.25; --M 32 = many-sample check: if the code is right, noise falls with M) and the
standard RGA online gradient gR (rank-decayed top-16 of -G, tau 16, as rga2.train phase 2).
1) noise: cosine(gA, gB) per trace, and between the sums over all n_grad traces (1 = pure signal, 0 = pure noise).
2) direction: one plain step theta - eps * |theta| * g / |g| (one norm over all layers) with g = sum gA+gB, sum gR, or a random
   direction; on the held-out test traces: own-top-K KL, and the KL of one Gumbel sample at temp 0.25 (what grpo optimises). A correctly signed gradient must lower KL for a small enough eps.
Note: training uses AdamW + clipping, this uses a plain normalised step: it tests the direction, not the optimiser."""
import argparse, glob, json, os, random, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rga2.model import FrozenLM
from rga2.sparse import Trace, sparse_forward, keep_from_order, top_keys, soft_target, kl_sum, eval_kl
from rga2.indexer import load_indexers
from rga2.lookthere import Tap
from rga2.opshap import shap_step
ap = argparse.ArgumentParser(); ap.add_argument("--ckpts", required=True); ap.add_argument("--n_grad", type=int, default=64)
ap.add_argument("--M", type=int, default=4); ap.add_argument("--null", action="store_true", help="control: values swapped between independent samples"); ap.add_argument("--n_test", type=int, default=10 ** 9); ap.add_argument("--out", required=True); a = ap.parse_args()
K = 16; L0 = 2; lm = FrozenLM("Qwen/Qwen3-4B"); torch.manual_seed(0)
trace = lambda f: (lambda ex: Trace(lm, ex["ids"][:8192].cuda(), ex["P_prompt"], 64, L0, 26) if min(len(ex["ids"]), 8192) - ex["P_prompt"] >= 128 else None)(torch.load(f, weights_only=False))
train = random.Random(0).sample(sorted(glob.glob("gsm/traces_4b_apigen/*.pt")), 3 * a.n_grad); test = sorted(glob.glob("analysis/apigen4b/traces/*.pt"))[:a.n_test]


def rga_grad(tr, nets):
    G = [torch.zeros(tr.T, tr.T, device="cuda") for _ in nets]
    xs = {}
    class NoGrad(Tap):
        def score(s, r, x, pos):
            with torch.no_grad(): return super().score(r, x, pos)
    x, _, _ = sparse_forward(lm, tr, L0, indexers=[NoGrad(n, j, xs) for j, n in enumerate(nets)], K=K, gbufs=G)
    kl_sum(lm, x, tr).backward(); del x
    ok = tr.cand.any(-1)
    for j, n in enumerate(nets):
        q = soft_target(top_keys(-G[j], tr.cand, K), tr.cand, 16.)
        lp = torch.log_softmax(n.score(tr.r, xs[j].float(), tr.pos).masked_fill(~tr.cand, -1e4), -1)
        (-(q * lp).sum(-1)[ok].mean()).backward()


for spec in a.ckpts.split(","):
    name, path = spec.split("=", 1); nets = load_indexers(path)[1]; P = [p for n in nets for p in n.parameters()]
    for p in P: p.requires_grad_(True)
    def grab():
        g = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten() for p in P]).clone()
        for p in P: p.grad = None
        return g
    S = dict(A=0., B=0., R=0.); cs = []; csR = []; n = 0; info = []
    for f in train:
        if n == a.n_grad: break
        tr = trace(f)
        if tr is None or tr.T > 3000: continue                        # memory of --M 32; same traces for every M
        g = {}
        for w in "AB": info.append(shap_step(lm, tr, L0, nets, K, M=a.M, null=a.null)); g[w] = grab()
        rga_grad(tr, nets); g["R"] = grab(); n += 1
        cs.append(float(torch.cosine_similarity(g["A"], g["B"], 0))); csR.append(float(torch.cosine_similarity(g["A"], g["R"], 0)))
        for w in g: S[w] = S[w] + g[w]
        del tr, g; torch.cuda.empty_cache()
    cos = lambda x, y: float(torch.cosine_similarity(x, y, 0))
    print(f"\n== {name} M={a.M} null={a.null}: {n} training traces | per-trace cos(gA,gB) {sum(cs) / n:.4f}  cos(gA,gRGA) {sum(csR) / n:.4f} | summed cos(gA,gB) {cos(S['A'], S['B']):.4f}  cos(gA+gB,gRGA) {cos(S['A'] + S['B'], S['R']):.4f}", flush=True)
    th = [p.detach().clone() for p in P]; nt = float(torch.cat([t.flatten() for t in th]).norm()); KL = {}; KS = {}
    def step(d, eps):
        i = 0
        with torch.no_grad():
            for p, t in zip(P, th): p.copy_(t if d is None else t - eps * nt * d[i:i + t.numel()].view_as(t) / d.norm()); i += t.numel()
    print(f"   alpha mean {sum(i[1] for i in info) / len(info):.4f} (zero in {sum(i[1] == 0 for i in info)}/{len(info)})  R2 of additive fit, generated rows, mean {sum(i[2] for i in info) / len(info):.4f}  KL of sampled sets {sum(i[0] for i in info) / len(info):.4f}", flush=True)
    dirs = dict(shap=S["A"] + S["B"], rga=S["R"], random=torch.randn_like(S["A"]))
    arms = [("start", None, 0.)] + [(f"{d}@{e}", dirs[d], e) for d in dirs for e in (1e-5, 3e-5, 1e-4, 3e-4, 1e-3)]
    for f in test:
        tr = trace(f)
        if tr is None: continue
        for an, d, e in arms:
            step(d, e); KL.setdefault(an, []).append(float(eval_kl(lm, tr, L0, indexers=nets, K=K)))
            torch.manual_seed(len(KL["start"])); KS.setdefault(an, []).append(float(eval_kl(lm, tr, L0, indexers=nets, K=K, select=lambda j, s: keep_from_order(
                tr.base, top_keys(s / 0.25 - torch.empty_like(s).exponential_().clamp_min(1e-20).log(), tr.cand, K), K))))   # same noise for every arm
        del tr
    for an, v in KL.items():
        b = KL["start"]; print(f"  {an:13} KL {sum(v) / len(v):.4f}  lower than start on {sum(x < y for x, y in zip(v, b))}/{len(v)} traces | sampled-policy KL {sum(KS[an]) / len(v):.4f}  lower on {sum(x < y for x, y in zip(KS[an], KS['start']))}/{len(v)}", flush=True)
    with open(a.out, "a") as f: f.write(json.dumps(dict(ck=name, n=n, cos_AB=cs, cos_AR=csR, KL=KL, KS=KS, M=a.M, null=a.null)) + "\n")
    step(None, 0.)
