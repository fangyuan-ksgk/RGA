"""Two-phase indexer training, plus the offline labelling it needs.

  python -m rga2.train label-rga  --model M --traces cot/calib --out labels/A          # label A (shared, recursive)
  python -m rga2.train phase1     --model M --labels labels/A --out p1.pt              # supervise one indexer on A
  python -m rga2.train label-attn --model M --traces cot/calib --out labels/attn       # DSA phase-1 target (attention mass)
  python -m rga2.train phase1 --dsa --model M --labels labels/A --attn_labels labels/attn --out p1_dsa.pt
  python -m rga2.train label-lsl  --model M --labels labels/A --out labels/B [--start indexer --indexer p2.pt]
  python -m rga2.train phase2     --model M --labels labels/A [--anchor labels/B] --init p1.pt --out p2.pt
  python -m rga2.train eval       --model M --labels labels/A_heldout --ckpt p2.pt

Phase 1 (offline, like DSA's dense warm-up but with RGA targets instead of attention scores): one indexer, inputs from
the dense model, cross-entropy to the rank-decayed label-A order.

Phase 2 (online, per layer): copy the phase-1 indexer to every sparse layer. Each step: sample a trace and a budget K;
run the sparse forward where every layer's indexer picks its own top-K from the current sparse state; one backward of
KL(full || sparse) gives every layer's gate gradient G at the indexer's own selection ("online GA"). Each layer's
target = rank-decayed top-128 of -G  +  lam * anchor (label A shared, or label B per layer)."""
import argparse, glob, json, math, os, random, time
import torch
import torch.nn.functional as F
from .model import FrozenLM
from .indexer import Indexer, load_indexers
from .sparse import Trace, sparse_forward, kl_sum, soft_target, top_keys, eval_kl, keep_from_order
from . import labels as L

ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["label-rga", "label-attn", "phase1", "label-lsl", "phase2", "eval"])
ap.add_argument("--attn_labels", help="phase1 --dsa: label-attn dir (same basenames as --labels)"); ap.add_argument("--stream", action="store_true", help="phase1: recompute the dense pass per step instead of caching every trace's hidden states on CPU (needed for corpora of thousands of 4096-token traces)")
ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
ap.add_argument("--traces", help="dir of collected traces (*.pt with ids, P_prompt, dataset)")
ap.add_argument("--labels", help="label-A dir"); ap.add_argument("--anchor", help="phase 2: label-B dir (default: label A)"); ap.add_argument("--onpolicy", help="phase 2: extra trace dir (rga2.jsonl_to_traces files, no labels) sampled with prob --onp_frac; online GA term only on those steps"); ap.add_argument("--onp_frac", type=float, default=0.5); ap.add_argument("--train_W", type=int, help="phase 2: override the window W of every trace (labels made with a larger W stay valid: their keys are a subset of the new candidates)")
ap.add_argument("--out"); ap.add_argument("--init"); ap.add_argument("--ckpt"); ap.add_argument("--indexer")
ap.add_argument("--L0", type=int, default=2); ap.add_argument("--W", type=int, default=64)
ap.add_argument("--target_k", type=int, help="phase 2 RGA: size of the online target (top-n of -G). Default: --kmax (old behaviour; agy found this cut it to 16)")
ap.add_argument("--dsa_topk", type=int, default=0, help="phase 2 DSA: keep only the top-k attention-mass keys per row in the target, renormalised (user 2026-12-03: DSA target 16 like RGA); 0 = all keys")
ap.add_argument("--pos_target", action="store_true", help="phase 2 RGA: target only keys with -G > 0 and skip rows with none (agy found all-zero G rows, e.g. prompt rows, were supervised)")
ap.add_argument("--key_layer", type=int, default=20, help="20 for 0.6B, 26 for 4B/8B")
ap.add_argument("--max_len", type=int, default=2048, help="labels use only the first max_len tokens of each trace")
ap.add_argument("--heads", type=int, default=4); ap.add_argument("--d", type=int, default=64)
ap.add_argument("--steps", type=int, default=3000); ap.add_argument("--lr", type=float)
ap.add_argument("--tau", type=float, default=16.); ap.add_argument("--lam", type=float, default=0.5)
ap.add_argument("--kmin", type=int, default=16); ap.add_argument("--kmax", type=int, default=128)
ap.add_argument("--expand_heads", type=int, default=0, help="phase 2: widen each indexer from the init checkpoint's H heads to this many (copies of the old heads + small noise on wq/wq2; ww/ww2 scaled by 1/sqrt(r) so scores start unchanged)"); ap.add_argument("--onp_perm", action="store_true", help="phase 2: visit on-policy traces in a shuffled order without replacement (each trace once per pass) instead of random.choice"); ap.add_argument("--k_mix", action="store_true"); ap.add_argument("--start", default="rga", choices=["rga", "indexer"])
ap.add_argument("--dyn", action="store_true", help="phase 2 (RGA): DYNAMIC budget. Each layer gets a calibration u = exp(a_l)*score + b_l that predicts log(value) of a key, value = -gate gradient (KL saved by attending to it). A price per key (KL units) is sampled log-uniform in [--price_min, --price_max] each step; the forward keeps every candidate with u > log(price) (at most --kcap per query), so the number of keys varies per query and per layer; BCE(sigmoid(u - log price), value > price) is added to the ranking loss with weight --bce. The first --dyn_warm steps select a fixed top-K while the calibration settles.")
ap.add_argument("--price_min", type=float, default=3e-6); ap.add_argument("--price_max", type=float, default=1e-3); ap.add_argument("--kcap", type=int, default=256); ap.add_argument("--bce", type=float, default=1.0); ap.add_argument("--dyn_warm", type=int, default=100); ap.add_argument("--dyn_norm", action="store_true", help="phase2 --dyn: value of key j at query t = -G[t,j] * 1000 / (T - t), i.e. KL saved per 1000 later positions, so late queries are not priced as cheap just because fewer tokens follow them")
ap.add_argument("--lt", choices=["grpo", "judge", "shap"], help="phase 2: targets judged by the real KL of whole key sets, see rga2/lookthere.py"); ap.add_argument("--lt_m", type=int, default=4); ap.add_argument("--lt_noq", action="store_true"); ap.add_argument("--lt_ent", type=float, default=0.); ap.add_argument("--lt_temp", type=float, default=0.25)
ap.add_argument("--dsa", action="store_true", help="phase 2 BASELINE (DeepSeek Sparse Attention objective): each layer's indexer is trained with KL(attention distribution of that layer, summed over heads, restricted to the selectable keys || softmax(indexer scores)); no gate gradients. Same data, init, steps, selection-in-the-loop forward."); ap.add_argument("--ks", default="8,16,32,64"); ap.add_argument("--shard", default="0/1"); ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
torch.manual_seed(args.seed); random.seed(args.seed); torch.backends.cuda.matmul.allow_tf32 = True
lm = FrozenLM(args.model)


def provenance():
    """agy: pin args, memory/kernel env flags and source hashes into logs and checkpoints."""
    import hashlib
    d = os.path.dirname(os.path.abspath(__file__))
    return dict(args=vars(args), env={k: os.environ.get(k) for k in ("GA_GSUM", "GA_TRITON", "P2_IDXCKPT", "P2_LAYERWISE", "P2_CKPT")},
                code_sha={f: hashlib.sha256(open(os.path.join(d, f), "rb").read()).hexdigest()[:12] for f in ("train.py", "sparse.py", "indexer.py", "labels.py", "ga_triton.py", "lookthere.py", "opshap.py")})


def load_label(f):
    """label file (new or old format) -> (trace ids on GPU, P, W, label dict)."""
    lab = torch.load(f, weights_only=False)
    ex = torch.load(lab["fn"], weights_only=False)
    T = lab["T"]; P = lab.get("P", lab.get("Pp"))
    return ex["ids"][:T].cuda(), P, lab.get("W", args.W), lab


def label_files(d):
    si, sn = map(int, args.shard.split("/"))
    return sorted(glob.glob(f"{d}/*.pt"))[si::sn]


# ------------------------------------------------------------------------------------------------ labelling
def cmd_label_rga():
    os.makedirs(args.out, exist_ok=True)
    for fn in label_files(args.traces):
        out = f"{args.out}/{os.path.basename(fn)}"
        if os.path.exists(out): continue
        ex = torch.load(fn, weights_only=False); ids = ex["ids"][:args.max_len].cuda(); P = ex["P_prompt"]
        if len(ids) - P < 2 * args.W: continue
        t0 = time.time(); tr = Trace(lm, ids, P, args.W, args.L0, args.key_layer)
        order, kls = L.offline_rga(lm, tr, args.L0)
        torch.save(dict(fn=fn, dataset=ex["dataset"], P=P, T=tr.T, W=args.W, L0=args.L0, rga=order.short().cpu(), kl=kls), out)
        print(os.path.basename(fn), f"T={tr.T} KL by round {[round(v, 3) for v in kls]} {time.time() - t0:.0f}s", flush=True)


@torch.no_grad()
def cmd_label_attn():
    """DSA phase-1 target for the SHARED phase-1 indexer: attention probabilities of every sparse layer (L0..), summed over all
    query heads and layers, restricted to the selectable keys (not sink/window), renormalised per query row. Stored as the
    top-128 keys and their probabilities (float16) per row, i.e. the same sparse format as the RGA label order."""
    from .sparse import base_and_candidates
    os.makedirs(args.out, exist_ok=True)
    for fn in label_files(args.traces):
        out = f"{args.out}/{os.path.basename(fn)}"
        if os.path.exists(out): continue
        ex = torch.load(fn, weights_only=False); ids = ex["ids"][:args.max_len].cuda(); P = ex["P_prompt"]
        if len(ids) - P < 2 * args.W: continue
        t0 = time.time(); T = len(ids); pos = torch.arange(T, device="cuda"); cos, sin = lm.rope(pos)
        _, cand = base_and_candidates(T, P, args.W)
        A = torch.zeros(T, T, device="cuda"); x = lm.embed(ids[None]); scale = 1 / math.sqrt(lm.D)
        for li in range(lm.n_layers):
            q, k, v = lm.qkv(li, x, cos, sin)
            if li >= args.L0:
                Hk = k.shape[1]; rep = q.shape[1] // Hk; kf = k[0].float()
                for c in range(0, T, 256):
                    r = pos[c:c + 256]; qg = q[0][:, r].float().view(Hk, rep, len(r), lm.D)
                    a = torch.einsum("gqtd,gsd->gqts", qg, kf) * scale
                    A[r] += a.masked_fill(pos[None, None, None] > r[None, None, :, None], float("-inf")).softmax(-1).sum((0, 1))
            x = lm.post(li, x, F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True))
        A = A * cand; A = A / A.sum(-1, keepdim=True).clamp_min(1e-12)
        w, idx = A.topk(min(128, T), -1); idx = torch.where(w > 0, idx, torch.full_like(idx, -1))
        torch.save(dict(fn=fn, dataset=ex["dataset"], P=P, T=T, W=args.W, L0=args.L0, attn_idx=idx.short().cpu(), attn_w=w.half().cpu(),
                        mass_top128=float(w.sum(-1)[cand.any(-1)].mean())), out)
        print(os.path.basename(fn), f"T={T} top-128 mass {float(w.sum(-1)[cand.any(-1)].mean()):.3f} {time.time() - t0:.1f}s", flush=True)


def cmd_label_lsl():
    os.makedirs(args.out, exist_ok=True)
    nets = load_indexers(args.indexer)[1] if args.start == "indexer" else None
    for f in label_files(args.labels):
        out = f"{args.out}/{os.path.basename(f)}"
        if os.path.exists(out): continue
        ids, P, W, lab = load_label(f); t0 = time.time(); tr = Trace(lm, ids, P, W, args.L0, args.key_layer)
        orders, kl = L.layer_sequential(lm, tr, args.L0, args.start, indexers=nets, rga_order=lab["rga"])
        torch.save(dict(fn=lab["fn"], T=tr.T, P=P, W=W, orders=orders.short().cpu(), kl=kl), out)
        print(os.path.basename(f), f"T={tr.T} KL@16 {kl:.4f} {time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------------------------------------ phase 1
def cmd_phase1():
    """One shared indexer on dense inputs. Target: rank-decayed RGA label order (default) or, with --dsa, the attention-mass
    distribution from label-attn (DSA's dense warm-up, aggregated over sparse layers because the phase-1 indexer is shared).
    Both arms use the same label files (basenames present in both dirs), rows, steps, optimiser and seed."""
    files = label_files(args.labels)
    if args.attn_labels: files = [f for f in files if os.path.exists(f"{args.attn_labels}/{os.path.basename(f)}")]
    assert not args.dsa or args.attn_labels, "phase1 --dsa needs --attn_labels"

    def item(f):
        ids, P, W, lab = load_label(f); T = len(ids)
        if args.dsa:
            al = torch.load(f"{args.attn_labels}/{os.path.basename(f)}", weights_only=False); assert al["T"] == T
            order, wts = al["attn_idx"].long(), al["attn_w"].float()
        else:
            order, wts = lab["rga"].long(), None
        rows = [t for t in range(T) if (order[t] >= 0).any()]          # prompt rows are sparse too
        return dict(ids=ids, order=order, wts=wts, rows=rows, T=T, P=P, W=W)

    def hidden(d):
        _, hs = lm.dense_pass(d["ids"], keep_layers={args.L0, args.key_layer}); return hs[args.key_layer].float(), hs[args.L0].float()

    if args.stream: data = files
    else:
        data = []
        for f in files:                                                   # dense inputs once, kept on CPU
            d = item(f); r, x = hidden(d); d.update(r=r.cpu(), x=x.cpu()); data.append(d)
    prov = provenance(); print("provenance", json.dumps(prov, sort_keys=True), flush=True)
    print("traces", len(data), "target", "DSA attention mass" if args.dsa else "RGA order", "stream" if args.stream else "cached", flush=True)
    net = Indexer(lm.d_model, args.heads, args.d, key_layer=args.key_layer).cuda()
    lr = args.lr or 1e-3
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=args.steps, pct_start=0.05)
    t0 = time.time()
    for step in range(args.steps):
        d = random.choice(data)
        if args.stream: d = item(d); r, x = hidden(d)
        else: r, x = d["r"].cuda(), d["x"].cuda()
        T = d["T"]
        rows = torch.tensor(random.sample(d["rows"], min(256, len(d["rows"]))), device="cuda")
        pos = torch.arange(T, device="cuda")
        q, w = net.query(torch.cat([r[:1], r[:-1]])[rows], x[rows], rows)
        s = net.logits(q, w, net.key(r, x, pos))                             # [Q, T]
        cand = (pos[None] > 0) & (pos[None] <= rows[:, None] - d["W"])
        o = d["order"][rows.cpu()].cuda()
        if args.dsa:                                                         # stored attention probabilities, renormalised on cand
            tgt = torch.zeros(len(rows), T, device="cuda").scatter_add_(1, o.clamp_min(0), d["wts"][rows.cpu()].cuda() * (o >= 0)) * cand
            tgt = tgt / tgt.sum(-1, keepdim=True).clamp_min(1e-9)
        else:
            tgt = soft_target(o, cand, args.tau)
        loss = -(tgt * F.log_softmax(s.masked_fill(~cand, -1e4), -1)).sum(-1).mean()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        if step % 200 == 0 or step == args.steps - 1: print(step, f"loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
    torch.save(dict(**prov, cfg=net.cfg, state=net.state_dict(), target="dsa" if args.dsa else "rga", files=[os.path.basename(f) for f in files]), args.out)


# ------------------------------------------------------------------------------------------------ phase 2
def cmd_phase2():
    files = label_files(args.labels)
    if args.anchor: files = [f for f in files if os.path.exists(f"{args.anchor}/{os.path.basename(f)}")]
    nL = lm.n_layers - args.L0
    p1 = torch.load(args.init, weights_only=False)
    nets = []
    for _ in range(nL):
        n = Indexer(lm.d_model, p1["cfg"]["n_heads"], p1["cfg"]["d"], key_layer=args.key_layer, k_mix=args.k_mix)
        n.load_state_dict(p1["states"][len(nets)] if "states" in p1 else p1["state"], strict=False)   # p2 ckpt: per-layer states; p1: shared (k_mix branch starts at zero)
        if args.expand_heads and args.expand_heads != n.nh:
            H0, r = n.nh, args.expand_heads // n.nh; assert H0 * r == args.expand_heads
            m = Indexer(lm.d_model, args.expand_heads, n.d, key_layer=args.key_layer, k_mix=args.k_mix)
            sd = n.state_dict(); new = {}
            for k_, v in sd.items():
                if k_.split(".")[0] in ("wq", "wq2"):
                    v = v.view(H0, n.d, -1).repeat(r, 1, 1).view(H0 * r * n.d, -1); v = v + 0.01 * v.std() * torch.randn_like(v)
                elif k_.split(".")[0] in ("ww", "ww2"):
                    v = v.repeat(r, 1) / math.sqrt(r)
                new[k_] = v
            m.load_state_dict(new); n = m
        nets.append(n.cuda())
    params = [p for n in nets for p in n.parameters()]
    lr = args.lr or 3e-4
    calib = None
    if args.dyn:                                   # per layer (log a, b): u = exp(log a) * score + b predicts log(value of the key)
        calib = torch.zeros(nL, 2, device="cuda"); calib[:, 1] = math.log(math.sqrt(args.price_min * args.price_max))
        if p1.get("calib") is not None: calib = torch.tensor(p1["calib"], device="cuda")
        calib.requires_grad_(True)
        opt = torch.optim.AdamW([{"params": params}, {"params": [calib], "lr": 1e-2, "weight_decay": 0.}], lr=lr, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, [lr, 1e-2], total_steps=args.steps, pct_start=0.05)
    else:
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=args.steps, pct_start=0.05)
    onp = sorted(glob.glob(f"{args.onpolicy}/*.pt")) if args.onpolicy else []
    onp_order = []
    if args.onp_perm:
        for _ in range(args.steps // max(1, len(onp)) + 1): onp_order += random.sample(onp, len(onp))
        onp_order = onp_order[::-1]
    assert not (args.lt and (args.dsa or args.dyn)), "--lt excludes --dsa/--dyn"
    assert not (args.pos_target and args.dyn), "--pos_target with --dyn is not supported (would skip calibration on layers with no -G > 0)"
    prov = provenance(); print("provenance", json.dumps(prov, sort_keys=True), flush=True)
    print("traces", len(files), "on-policy traces", len(onp), "sparse layers", nL, flush=True); t0 = time.time(); hist = []
    for step in range(args.steps):
        if args.onpolicy and random.random() < args.onp_frac:
            ex = torch.load(onp_order.pop() if args.onp_perm else random.choice(onp), weights_only=False); ids, P, W, lab = ex["ids"][:args.max_len].cuda(), ex["P_prompt"], args.W, None
        else:
            f = random.choice(files); ids, P, W, lab = load_label(f)
        if args.train_W: W = args.train_W
        tr = Trace(lm, ids, P, W, args.L0, args.key_layer)
        K = int(round(math.exp(random.uniform(math.log(args.kmin), math.log(args.kmax)))))
        if args.dsa:                                  # DSA baseline: target = the layer's own attention mass
            DLW = os.environ.get("P2_LAYERWISE") == "1"   # memory only: dsa_loss backwards each layer's loss right away (8B ddc2_s1 OOM)
            if DLW: opt.zero_grad()
            loss, kl_tok = dsa_loss(lm, tr, nets, K, layerwise=DLW); hist.append(kl_tok)
            if not DLW: opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step()
            if step % 25 == 0 or step == args.steps - 1:
                print(step, f"K={K} DSA-loss {kl_tok:.4f} (avg25 {sum(hist[-25:]) / len(hist[-25:]):.4f}) {time.time() - t0:.0f}s", flush=True)
            continue
        if args.lt:                                   # key sets judged by the real KL (rga2/lookthere.py)
            from .lookthere import grpo_step, judge_step
            from .opshap import shap_step
            opt.zero_grad()
            if args.lt == "grpo": kl_tok, div = grpo_step(lm, tr, args.L0, nets, K, M=args.lt_m, temp=args.lt_temp, ent=args.lt_ent); ex_ = f" (sampled masks) keys differing {div:.2f}"
            elif args.lt == "shap": kl_s, al, r2, kl_tok = shap_step(lm, tr, args.L0, nets, K, M=args.lt_m, temp=args.lt_temp, noq=args.lt_noq); ex_ = f" (own top-K) sampled {kl_s:.4f} alpha {al:.4f} R2 {r2:.4f}"
            else: kl_tok, won = judge_step(lm, tr, args.L0, nets, K); ex_ = f" swaps won {won:.2f}"
            hist.append(kl_tok); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step()
            if step % 25 == 0 or step == args.steps - 1:
                print(step, f"K={K} KL/tok {kl_tok:.4f} (avg25 {sum(hist[-25:]) / len(hist[-25:]):.4f}){ex_} {time.time() - t0:.0f}s", flush=True)
            continue
        # online GA: indexers select, one backward measures G at their own selection
        gbufs = [torch.zeros(tr.T, tr.T, device="cuda") for _ in range(nL)]
        sel = None
        if args.dyn:
            price = math.exp(random.uniform(math.log(args.price_min), math.log(args.price_max))); lp = math.log(price)
            if step >= args.dyn_warm:
                def sel(j, s_):
                    u = calib[j, 0].detach().exp() * s_ + calib[j, 1].detach()
                    return keep_from_order(tr.base, top_keys(u, tr.cand & (u > lp), args.kcap), args.kcap)
        x, used, scores = sparse_forward(lm, tr, args.L0, indexers=nets, K=K, gbufs=gbufs, select=sel)
        Lsp = kl_sum(lm, x, tr); Lsp.backward(); hist.append(Lsp.item() / tr.n_pred)
        if lab is None: anchors = None
        elif args.anchor:
            B = torch.load(f"{args.anchor}/{os.path.basename(f)}", weights_only=False)["orders"].cuda().long()
            anchors = [soft_target(B[j], tr.cand, args.tau) for j in range(nL)]
        else:
            anchors = [soft_target(lab["rga"].cuda().long(), tr.cand, args.tau)] * nL
        rows = torch.arange(0, tr.T, device="cuda"); rows = rows[tr.cand[rows].any(-1)]   # prompt rows are sparse too
        loss = 0.
        LW = os.environ.get("P2_LAYERWISE") == "1" and not args.dyn   # backward each layer's loss right away (same summed gradient; each
        if LW: opt.zero_grad()                                          # layer's loss only reaches its own indexer) and free its [T,T]
        for j in range(nL):                                             # buffers: 8B at T=8192 OOMs holding all 34 loss graphs at once
            if LW: loss = 0.
            if args.pos_target:   # agy fix 3: only keys whose removal raises KL (-G > 0) are targets; rows with none are not supervised
                good = tr.cand & (-gbufs[j] > 0); rj = rows[good[rows].any(-1)]
                online = soft_target(top_keys(-gbufs[j], good, args.target_k or args.kmax), good, args.tau)
            else:
                rj = rows; online = soft_target(top_keys(-gbufs[j], tr.cand, args.target_k or args.kmax), tr.cand, args.tau)   # agy fix 2: --target_k
            if len(rj) == 0:
                if LW: gbufs[j] = scores[j] = None
                continue
            logp = F.log_softmax(scores[j][rj].masked_fill(~tr.cand[rj], -1e4), -1)
            loss = loss - (online[rj] * logp).sum(-1).mean() - (args.lam * (anchors[j][rj] * logp).sum(-1).mean() if anchors is not None else 0.)
            if args.dyn:                               # calibration: is this key worth the price?
                c = tr.cand[rows]
                z = (calib[j, 0].exp() * scores[j][rows] + calib[j, 1] - lp)[c]
                val = -gbufs[j][rows]
                if args.dyn_norm: val = val * (1000. / (tr.T - rows).float())[:, None]
                y = (val > price)[c].float()
                loss = loss + args.bce * F.binary_cross_entropy_with_logits(z, y)
            if LW: loss.backward(); gbufs[j] = scores[j] = online = logp = None
        if not LW: opt.zero_grad(); (loss.backward() if torch.is_tensor(loss) else None)   # all layers skipped -> no update
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step()
        del gbufs, scores, x
        if step % 25 == 0 or step == args.steps - 1:
            dl = ""
            if args.dyn:
                nk = torch.stack([(u_ & tr.cand)[rows].sum(-1).float().mean() for u_ in used])
                dl = f" price {price:.1e} keys/layer mean {nk.mean():.1f} (min {nk.min():.1f} max {nk.max():.1f}){' [warm: fixed K]' if sel is None else ''}"
            print(step, f"K={K} KL/tok {hist[-1]:.4f} (avg25 {sum(hist[-25:]) / len(hist[-25:]):.4f}){dl} {time.time() - t0:.0f}s", flush=True)
    torch.save(dict(**prov, cfg=nets[0].cfg, segs=list(range(args.L0, lm.n_layers)), states=[n.state_dict() for n in nets],
                    calib=calib.detach().cpu().tolist() if calib is not None else None,
                    dyn=dict(price_min=args.price_min, price_max=args.price_max, kcap=args.kcap) if args.dyn else None), args.out)


def dsa_loss(lm, tr, nets, K, chunk=512, layerwise=False):
    """DeepSeek-V3.2 (DSA) indexer objective, on the same selection-in-the-loop forward as phase 2: at sparse layer li,
    target p[t, s] = attention probability of query t on key s in layer li (from the layer's actual input, all keys,
    summed over heads), kept on the selectable keys and renormalised; loss = cross-entropy(p, softmax(indexer scores)).
    The model forward continues with the indexer's own top-K (as at decode). Returns (loss, mean KL-part per row)."""
    from .sparse import keep_from_order, GatedAttention
    x = tr.h_L0; loss = 0.; tot = 0.
    rows = torch.arange(tr.T, device="cuda"); rows = rows[tr.cand[rows].any(-1)]
    scale = 1 / math.sqrt(lm.D); i = torch.arange(tr.T, device="cuda")
    for j, li in enumerate(range(args.L0, lm.n_layers)):
        s = nets[j].score(tr.r, x[0].float(), tr.pos)
        with torch.no_grad():
            q, k, v = lm.qkv(li, x, tr.cos, tr.sin)
            Hk = k.shape[1]; rep = q.shape[1] // Hk; kf = k[0].float()
            tgt = torch.empty(len(rows), tr.T, device="cuda")
            for c in range(0, len(rows), chunk):
                r = rows[c:c + chunk]
                qg = q[0][:, r].float().view(Hk, rep, len(r), lm.D)
                a = torch.einsum("gqtd,gsd->gqts", qg, kf) * scale
                a = a.masked_fill(i[None, None, None] > r[None, None, :, None], float("-inf")).softmax(-1).sum((0, 1))
                a = a * tr.cand[r]
                if args.dsa_topk:                                           # top-k of the attention mass only (user: DSA target 16, like RGA)
                    tv, ti = a.topk(min(args.dsa_topk, a.shape[1]), -1); a = torch.zeros_like(a).scatter_(1, ti, tv)   # NOT v/ix: v holds the attention values (shadowing bug, 2026-12-03)
                tgt[c:c + chunk] = a / a.sum(-1, keepdim=True).clamp_min(1e-12)
            keep = keep_from_order(tr.base, top_keys(s.detach(), tr.cand, K), K)
            x = lm.post(li, x, GatedAttention.apply(q, k, v, keep, None))
        logp = F.log_softmax(s[rows].masked_fill(~tr.cand[rows], -1e4), -1)
        ce = -(tgt * logp).sum(-1).mean()
        if layerwise: ce.backward(); ce = ce.detach()   # s depends only on nets[j] (x, tr.r built without grad): same summed gradient
        loss = loss + ce
        tot += float(ce) + float((tgt * tgt.clamp_min(1e-30).log()).sum(-1).mean())
        del tgt, s, logp
    return loss, tot / len(nets)


def cmd_eval():
    _, nets = load_indexers(args.ckpt)
    for f in label_files(args.labels):
        ids, P, W, lab = load_label(f); tr = Trace(lm, ids, P, W, args.L0, args.key_layer)
        res = {f"@{k}": eval_kl(lm, tr, args.L0, indexers=nets, K=int(k)) for k in args.ks.split(",")}
        print(os.path.basename(f), json.dumps({k: round(v, 4) for k, v in res.items()}), flush=True)


dict(label_rga=cmd_label_rga, label_attn=cmd_label_attn, label_lsl=cmd_label_lsl, phase1=cmd_phase1, phase2=cmd_phase2, eval=cmd_eval)[args.cmd.replace("-", "_")]()
