"""Phase-2 GRPO with a budget chosen by the indexer itself (user 2026-12-23).

Policy, per sparse layer j, query t and candidate key s (the DYN_CAP best-scored keys of the row), see decode.cut_logits:
    P(keep s | t) = sigmoid( exp(a_j) * (score_j[t, s] - ref_j(t)) / sd_j(t) - shift_j(t) ),   shift_j(t) = wr_j . rms(r_{t-1}) + wx_j . rms(x_t) + b_j
score_j is the indexer's per-token-pair score, so WHICH keys and HOW MANY both follow from the indexer. ref_j(t) lies between the row's K-th and
(K+1)-th best score, so shift = 0 is exactly the fixed top-K budget and GRPO starts there. Evaluation is deterministic: keep iff the logit is > 0.

  init : wrap a trained indexer (shift = 0); a_j is set so that sampling changes about --explore keys per row.
  train: each step samples M answers per question. Tokens are greedy, the keep/drop choices are the only randomness, and prompt and answer
         run through the sparse decoder exactly as in eval_sparse.py. Reward = answer correct (unfinished = wrong), advantage normalised
         within the question's group. log-prob is recomputed by replaying the recorded masks. The expected number of keys is
         differentiable, so its cost is a direct gradient (not REINFORCE), with a multiplier that holds the mean at --target keys.
  --null: control, advantages shuffled within each group. --rga: adds the online RGA ranking loss measured on the same answers.
"""
import argparse, json, math, os, random, sys, time
CAP = int(os.environ.setdefault("DYN_CAP", "64")); os.environ.setdefault("DYN_PRICE", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.nn.functional as F
torch._dynamo.config.cache_size_limit = 1024; torch._dynamo.config.accumulated_cache_size_limit = 4096
from rga2.model import FrozenLM
from rga2.indexer import load_indexers
from rga2.sparse import GatedAttention, base_and_candidates, top_keys, keep_from_order, soft_target, Trace, sparse_forward, kl_sum
from rga2.decode import Decoder, IndexerBank, _rms, cut_logits

MID = set(range(9, 21))


def save(path, nets, cut, K, meta):
    torch.save(dict(cfg=nets[0].cfg, segs=list(range(2, 2 + len(nets))), states=[n.state_dict() for n in nets], calib=[[0., 0.]] * len(nets),
                    cut=dict({k: v.detach().cpu() for k, v in cut.items()}, K=torch.tensor(K)), meta=meta), path)


@torch.no_grad()
def replay(lm, ids, L0, key_layer, base, pick):
    """sparse forward of one sequence. pick(j, x) -> keep mask [T,T]. Returns ([x entering each sparse layer], deep state r), as the decoder saw them."""
    T = len(ids); cos, sin = lm.rope(torch.arange(T, device="cuda")); x = lm.embed(ids[None]); X, r = [], None
    full = torch.ones(T, T, dtype=torch.bool, device="cuda").tril()
    for li in range(lm.n_layers):
        if li == key_layer: r = x[0].float()
        keep = full
        if li >= L0: X.append(x[0]); keep = pick(li - L0, x[0].float())
        x = lm.post(li, x, GatedAttention.apply(*lm.qkv(li, x, cos, sin), keep, None))
    return X, r


def policy(net, cut, K, j, r, x, pos, cand, idx=None):
    """-> keep logits [T, CAP], key indices [T, CAP] (-1 = none), raw scores [T, T]."""
    s = net.score(r, x, pos)                                                # idx: the list the decoder chose from (None = this score's own top CAP)
    if idx is None: idx = top_keys(s.detach(), cand, CAP); idx = F.pad(idx, (0, CAP - idx.shape[1]), value=-1)
    rp = torch.cat([torch.zeros_like(r[:1]), r[:-1]]); shift = _rms(rp) @ cut["wr"][j] + _rms(x) @ cut["wx"][j] + cut["b"][j]
    return cut_logits(s.gather(1, idx.clamp_min(0)), idx >= 0, K[j], cut["a"][j], shift), idx, s


def mask_of(idx, T):
    """[T, n] key indices (-1 = none) -> [T, T] bool."""
    m = torch.zeros(T, T, dtype=torch.int8, device=idx.device); m.scatter_add_(1, idx.clamp_min(0), (idx >= 0).to(torch.int8)); return m > 0


def main():
    ap = argparse.ArgumentParser(); A = ap.add_argument
    A("cmd", choices=["init", "train"]); A("--model", default="Qwen/Qwen3-4B"); A("--init"); A("--out"); A("--log")
    A("--traces", default="gsm/traces_4b"); A("--k", type=int, default=8); A("--kbig", type=int, default=16); A("--W", type=int, default=64)
    A("--steps", type=int, default=60); A("--Q", type=int, default=6); A("--M", type=int, default=4); A("--maxn", type=int, default=3072)
    A("--explore", type=float, default=2.); A("--lr", type=float, default=3e-5); A("--lr_cut", type=float, default=1e-4); A("--target", type=float, default=0., help="mean selected keys per layer; 0 = what the first step uses")
    A("--dual", type=float, default=0.5); A("--null", action="store_true"); A("--rga", type=float, default=0.); A("--seed", type=int, default=0)
    A("--mem", type=float, default=0., help="cap on this process's share of GPU memory"); A("--check", action="store_true", help="train: only test that the replay reproduces the decoder, then exit")
    a = ap.parse_args(); torch.manual_seed(a.seed); random.seed(a.seed); torch.backends.cuda.matmul.allow_tf32 = True
    if a.mem: torch.cuda.set_per_process_memory_fraction(a.mem)
    layers, nets = load_indexers(a.init); L0 = layers[0]; nL = len(nets); KL = nets[0].cfg["key_layer"]
    lm = FrozenLM(a.model); ck = torch.load(a.init, weights_only=False, map_location="cpu"); d = lm.d_model
    cut = ck.get("cut") or dict(a=torch.zeros(nL), b=torch.zeros(nL), wr=torch.zeros(nL, d), wx=torch.zeros(nL, d), K=torch.tensor([a.kbig if j + L0 in MID else a.k for j in range(nL)]))
    K = [int(v) for v in cut["K"]]; cut = {k: v.cuda().float().requires_grad_(True) for k, v in cut.items() if k != "K"}

    if a.cmd == "init":
        import glob
        acc = torch.zeros(nL, 41); grid = torch.linspace(-2., 6., 41)
        with torch.no_grad():
            for f in random.sample(sorted(glob.glob(f"{a.traces}/*.pt")), a.steps):
                ids = torch.load(f, weights_only=False)["ids"][:3072].cuda(); T = len(ids); pos = torch.arange(T, device="cuda"); base, cand = base_and_candidates(T, 0, a.W)
                r = lm.dense_pass(ids, {KL})[1][KL].float()
                X, r = replay(lm, ids, L0, KL, base, lambda j, x: keep_from_order(base, top_keys(nets[j].score(r, x, pos), cand, K[j]), K[j]))
                for j in range(nL):
                    u, idx, _ = policy(nets[j], cut, K, j, r, X[j].float(), pos, cand); rows = cand.sum(-1) > CAP; u = u[rows] / cut["a"][j].exp()
                    for g in range(41): acc[j, g] += float((-(u * grid[g].exp()).abs()).sigmoid().sum(-1).mean()) / a.steps   # expected choices that differ from top-K
        for j in range(nL): cut["a"].data[j] = grid[int((acc[j] - a.explore).abs().argmin())]
        print("a_j", [round(float(v), 1) for v in cut["a"]]); save(a.out, nets, cut, K, vars(a)); return

    # ---------------------------------------------------------------------------------------------- GRPO
    from scorers import boxed, mnorm, gold_math, G
    ds = G("gsm8ktrain"); tok = lm.tok; B = a.Q * a.M; order = random.sample(range(len(ds)), len(ds))
    def prompt(i):
        x = tok.apply_chat_template([{"role": "user", "content": ds[i]["question"] + "\nPut the final answer in \\boxed{}."}], add_generation_prompt=True, enable_thinking=True, return_tensors="pt")
        return (x["input_ids"] if hasattr(x, "keys") else x)[0]
    def correct(i, text):
        if "</think>" not in text: return 0.
        p = boxed(text.split("</think>")[-1]); return float(p is not None and mnorm(p) == gold_math("gsm8ktrain", i))
    Tmax = a.maxn + 520; lm.fuse(compile_ops=True); fused = lm.fused
    dec = Decoder(lm, a.init, k=a.k, W=a.W, B=B, Tmax=Tmax, graph=True, fast=True)
    if dec.cut is None: sys.exit("--init needs a cut-off: run init first")
    rec = torch.full((Tmax, nL, B, CAP), -1, dtype=torch.int16, device="cuda"); st = {"t": 0}; step0 = dec.step
    def step_rec():                                                        # fresh logistic noise, one decode step, record the kept keys
        if not a.check: u = torch.rand_like(dec.cut_noise).clamp_(1e-6, 1 - 1e-6); dec.cut_noise.copy_(u.log() - (-u).log1p())
        step0(); rec[st["t"]] = dec.sel_now; st["t"] += 1
    dec.step = step_rec
    params = [p for n in nets for p in n.parameters()]
    for n in nets: n.requires_grad_(True)
    opt = torch.optim.AdamW([{"params": params, "lr": a.lr}, {"params": [cut["wr"], cut["wx"]], "lr": a.lr_cut}, {"params": [cut["b"]], "lr": 100 * a.lr_cut}, {"params": [cut["a"]], "lr": 10 * a.lr_cut}], weight_decay=0.)
    lam, target = 0., a.target; log = open(a.log, "a") if a.log else None
    for step in range(a.steps):
        ts = time.time(); qs = []
        while len(qs) < a.Q:
            i = order.pop()
            if len(prompt(i)) <= 512: qs.append(i)
        P = [prompt(i) for i in qs for _ in range(a.M)]; rec.fill_(-1); st["t"] = 0; lm.fused = fused
        with torch.no_grad():
            bk = IndexerBank(nets); dec.bank.Wr.copy_(bk.Wr); dec.bank.Wk.copy_(bk.Wk); dec.bank.Wx.copy_(bk.Wx); del bk
            for k in cut: dec.cut[k].copy_(cut[k])
            outs = dec.generate_sparse_prefill(P, a.maxn)
        n_off = float((rec[600:1000] != -1).sum(-1).float().max()); assert n_off == CAP, f"decoder offered at most {n_off} keys per row, expected {CAP}"
        lm.fused = None; keys = float((dec.dyn_cnt.mean(1) / dec.dyn_tok.clamp_min(1)).mean()); tr_ = time.time() - ts
        R = torch.tensor([correct(qs[b // a.M], tok.decode(o)) for b, o in enumerate(outs)]).view(a.Q, a.M)
        unfinished = sum(len(o) >= a.maxn for o in outs) / B; target = target or keys
        adv = (R - R.mean(1, keepdim=True)) / R.std(1, keepdim=True).clamp_min(1e-6) * (R.std(1, keepdim=True) > 0)
        mixed = int((R.std(1) > 0).sum())
        if a.null: adv = torch.stack([v[torch.randperm(a.M)] for v in adv])
        adv = adv.view(-1); use = [b for b in range(B) if adv[b] != 0]; cost = sorted(set(use) | set(random.sample(range(B), min(4, B))))
        lam = max(-5., min(5., lam + a.dual * (keys - target) / target))
        opt.zero_grad(); ent = 0.
        for b in cost:
            ids = torch.cat([P[b].cuda(), torch.tensor(outs[b], device="cuda", dtype=torch.long)]); T = len(ids); pos = torch.arange(T, device="cuda")
            base, cand = base_and_candidates(T, 0, a.W); M_ = [mask_of(rec[:T, j, b].long(), T) for j in range(nL)]
            X, r = replay(lm, ids, L0, KL, base, lambda j, x: base | M_[j])
            G_ = None
            if a.rga and b in use:
                tr = Trace(lm, ids, len(P[b]), a.W, L0, KL); G_ = [torch.zeros(T, T, device="cuda") for _ in range(nL)]
                x, _, _ = sparse_forward(lm, tr, L0, keeps=[base | m for m in M_], gbufs=G_); kl_sum(lm, x, tr).backward(); del x, tr
            for j in range(nL):
                rj = rec[:T, j, b].long(); off = torch.where(rj < -1, -rj - 2, rj)       # never-decoded rows are all -1: they carry no choice and no cost
                u, idx, s = policy(nets[j], cut, K, j, r, X[j].float(), pos, cand, None if a.check else off); ok = idx >= 0; y = M_[j].gather(1, idx.clamp_min(0)) & ok
                if a.check:
                    mine = ok & (u > 0); ent += float((mine & y).sum() / (int((mine & ~y).sum()) + M_[j].sum()).clamp_min(1)) / nL / len(cost); continue
                us, y = u[ok], y[ok].float(); p = us.sigmoid()
                lp = -F.binary_cross_entropy_with_logits(us, y, reduction="sum")
                loss = -float(adv[b]) * lp / (T * nL) / max(len(use), 1) + lam * p.sum() / (T * nL) / len(cost) / target
                if G_ is not None:
                    rows = cand.any(-1); tgt = soft_target(top_keys(-G_[j], cand, 16), cand)[rows]
                    loss = loss - a.rga * (tgt * F.log_softmax(s[rows].masked_fill(~cand[rows], -1e4), -1)).sum(-1).mean() / nL / len(use)
                loss.backward(); ent += float((p * (1 - p)).detach().sum()) / (T * nL) / len(cost)
        if a.check: print(f"replay vs decoder: overlap of the kept keys {ent:.4f} on {len(cost)} answers; keys {keys:.2f}; correct {float(R.mean()):.2f}; unfinished {unfinished:.2f}; {tr_:.0f}s", flush=True); return
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0)); gc = float(torch.nn.utils.clip_grad_norm_(list(cut.values()), 1.0))
        if not math.isfinite(gn + gc): sys.exit(f"non-finite gradient at step {step}")
        opt.step()
        m = dict(step=step, acc=float(R.mean()), keys=keys, mixed=mixed, unfinished=unfinished, len=sum(map(len, outs)) / B, lam=lam, random_keys=ent, gn=gn, gn_cut=gc, t_roll=tr_, t=time.time() - ts, mem=torch.cuda.max_memory_allocated() / 2 ** 30)
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()}), flush=True)
        if log: log.write(json.dumps(m) + "\n"); log.flush()
        if (step + 1) % 20 == 0 or step == a.steps - 1: save(a.out, nets, cut, K, dict(vars(a), step=step + 1, target=target))


if __name__ == "__main__": main()
