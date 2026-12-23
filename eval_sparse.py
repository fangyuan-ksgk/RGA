"""Pinned evaluation: task accuracy under sparse attention. Nothing else is reported from any other script.

What happens, for every row (the dense reference row "full" and every indexer row), identically:
  * the chat prompt (problem + "Put the final answer in \\boxed{}", Qwen3 thinking mode) is fed token by token through
    the SAME decode step as generation -> the prompt is processed with sparse attention too (no dense prefill);
  * greedy decoding, the model's own argmax token is fed back every step (no teacher forcing of any kind);
  * sparse rows: layers 0..L0-1 attend densely (L0 = first indexer layer, 2); every other layer attends to
    token 0 (sink) + the last W tokens (window) + the k tokens chosen by that layer's indexer (or by the single indexer,
    shared by all layers, for single-indexer checkpoints). No re-prefill / rewrite / refresh, no dense fallback;
  * generation stops at <|im_end|>/EOS, after --maxn tokens, or when prompt+generated reaches --ctx (set it to the
    training context length); an answer counts only if </think> was written;
  * bfcl1 (BFCL single-turn tool calling): score = the <tool_call> blocks after </think> match the ground truth (bfcl_data.py);
  * score = last \\boxed{...} after </think>, compared with the reference answer by (a) string normalisation
    (scorers.mnorm) and, if the math-verify package is installed, (b) math-verify equivalence. Both are stored.
Rows of the same batch decode the same problems -> results are paired per problem (sign test in --summary).

  python eval_sparse.py --model Qwen/Qwen3-4B --rows full,A=ckpt_idx/a.pt,B=ckpt_idx/b.pt --out results/x.jsonl
  python eval_sparse.py --summary results/x.jsonl
"""
import argparse, json, os, sys, time
from math import comb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ap = argparse.ArgumentParser()
ap.add_argument("--model"); ap.add_argument("--rows", help="comma list: 'full' and/or name=checkpoint")
ap.add_argument("--dataset", default="mathheld", choices=["mathheld", "math500", "gsm8k", "gsm8ktrain", "bfcl1", "apigen", "mmlupro", "bbh", "code", "lcb", "tacotest", "ifeval"]); ap.add_argument("--items", default="0-999")
ap.add_argument("--k", type=int, default=8); ap.add_argument("--W", type=int, default=64)
ap.add_argument("--maxn", type=int, default=4096); ap.add_argument("--ctx", type=int, default=0, help="cap prompt+generated tokens per problem (= training context length); 0 = only --maxn"); ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--out"); ap.add_argument("--full_from", help="reuse the 'full' row from an earlier result file with the same model/dataset/maxn/ctx/batch (decoding is deterministic at a fixed batch size)"); ap.add_argument("--summary", help="print paired accuracy table of a result file and exit")
args = ap.parse_args()

try:
    from math_verify import parse as mv_parse, verify as mv_verify
except Exception:
    mv_parse = None


def sign_p(x, y):
    m = x + y
    return min(1., 2 * sum(comb(m, j) for j in range(min(x, y) + 1)) / 2 ** m) if m else 1.


def summary(fn):
    R = [json.loads(l) for l in open(fn)]
    cfg = R[0]["cfg"]; names = list(R[0]["res"]); key = "correct_mv" if all("correct_mv" in R[0]["res"][n] for n in names) else "correct"
    print(f"{fn}: {len(R)} problems | model {cfg['model']} k={cfg['k']} W={cfg['W']} maxn={cfg['maxn']} ctx={cfg.get('ctx', 0)} batch={cfg['batch']} prefill={cfg['prefill']} | scorer={key}")
    ref = "full" if "full" in names else names[0]
    for n in names:
        acc = 100 * sum(r["res"][n][key] for r in R) / len(R); unc = sum(not r["res"][n]["closed"] for r in R)
        if n == ref: print(f"  {n:16s} {acc:5.1f}%  unclosed {unc}"); continue
        x = sum(r["res"][ref][key] and not r["res"][n][key] for r in R); y = sum(r["res"][n][key] and not r["res"][ref][key] for r in R)
        dk = ""
        if "dyn_keys" in R[0]["res"][n]:     # token-weighted mean keys per layer: 1 sink + W window + selected
            tok = sum(r["res"][n]["dyn_tok"] for r in R); sel = sum(sum(r["res"][n]["dyn_keys"]) / len(r["res"][n]["dyn_keys"]) * r["res"][n]["dyn_tok"] for r in R) / max(tok, 1)
            dk = f"  keys/layer {1 + cfg['W'] + sel:.1f} (selected {sel:.1f})"
        print(f"  {n:16s} {acc:5.1f}%  unclosed {unc}  vs {ref}: {x}:{y} p={sign_p(x, y):.3g}{dk}")


if args.summary:
    summary(args.summary); sys.exit()

import torch
torch._dynamo.config.cache_size_limit = 1024; torch._dynamo.config.accumulated_cache_size_limit = 4096
from scorers import boxed, mnorm, gold_math, G
from rga2.model import FrozenLM
from rga2.decode import Decoder

ROWS = [(r, None) if r == "full" else tuple(r.split("=", 1)) for r in args.rows.split(",")]
lm = FrozenLM(args.model); lm.fuse(compile_ops=True); tok = lm.tok
if args.dataset == "bfcl1":
    import bfcl_data; ds = bfcl_data.pool(); field = None
elif args.dataset == "apigen":   # APIGen (xlam-function-calling-60k) test split = apigen_data.test(), items 0-999
    import apigen_data; ds = apigen_data.test(); field = None
elif args.dataset in ("mmlupro", "bbh", "code", "lcb", "tacotest", "ifeval"):
    import bench_extra; ds = bench_extra.load(args.dataset); field = None
else:
    ds = G(args.dataset); field = "question" if args.dataset.startswith("gsm8k") else "problem"
items = [i for part in args.items.split(",") for i in (range(int(part.split("-")[0]), int(part.split("-")[1]) + 1) if "-" in part else [int(part)])]
done = {json.loads(l)["i"] for l in open(args.out)} if os.path.exists(args.out) else set()
items = [i for i in items if i not in done]
cfg = dict(model=args.model, dataset=args.dataset, k=args.k, W=args.W, maxn=args.maxn, ctx=args.ctx, batch=args.batch, prefill="sparse (per-token, same step as decoding)",
           rows={n: c for n, c in ROWS}, scorer="mnorm" + ("+math-verify" if mv_parse else ""),
           diag_env={e: os.environ[e] for e in ("DENSE_LAYERS", "KBIG_LAYERS", "KBIG", "SEL_BASELINE", "SEL_SORT", "ORACLE_LAYERS", "ORACLE_HEAD_LAYERS", "STRIDE_N", "ORACLE_SCORE", "QUEST_PAGE", "DYN_PRICE", "DYN_CAP", "DYN_FLOOR", "DYN_MID", "DYN_LAYER_LOGP") if os.environ.get(e)})


def prompt(i):
    if args.dataset == "bfcl1":     # BFCL single-turn: the question messages + tools in the Qwen3 tool format
        e = ds[i]; ids = tok.apply_chat_template(e["messages"], tools=bfcl_data.tools(e), add_generation_prompt=True, enable_thinking=True, return_tensors="pt")
        return (ids["input_ids"] if hasattr(ids, "keys") else ids)[0]
    if args.dataset == "apigen":    # same rendering as bfcl1: user query + tools in the Qwen3 tool format
        e = ds[i]; ids = tok.apply_chat_template(apigen_data.messages(e), tools=apigen_data.tools(e), add_generation_prompt=True, enable_thinking=True, return_tensors="pt")
        return (ids["input_ids"] if hasattr(ids, "keys") else ids)[0]
    content = bench_extra.prompt(args.dataset, ds[i]) if field is None else ds[i][field] + "\nPut the final answer in \\boxed{}."
    ids = tok.apply_chat_template([{"role": "user", "content": content}],
                                  add_generation_prompt=True, enable_thinking=True, return_tensors="pt")
    return (ids["input_ids"] if hasattr(ids, "keys") else ids)[0]


def score(i, text):
    if args.dataset == "bfcl1":     # correct = tool calls written after </think> match the ground truth (bfcl_data.correct)
        closed = "</think>" in text; ok = closed and bfcl_data.correct(text.split("</think>")[-1], ds[i]["gt"])
        return dict(closed=closed, pred=None, correct=ok, correct_mv=ok)
    if args.dataset == "apigen":    # same scorer as bfcl1 (bfcl_data.correct via apigen_data.correct)
        closed = "</think>" in text; ok = closed and apigen_data.correct(text.split("</think>")[-1], ds[i])
        return dict(closed=closed, pred=None, correct=ok, correct_mv=ok)
    if args.dataset in ("mmlupro", "bbh", "code", "lcb", "tacotest", "ifeval"):
        closed = "</think>" in text; ok = closed and bench_extra.correct(args.dataset, ds[i], text.split("</think>")[-1])
        return dict(closed=closed, pred=None, correct=ok, correct_mv=ok)
    closed = "</think>" in text; ans = boxed(text.split("</think>")[-1]) if closed else None
    gold_raw = ds[i]["answer"]
    d = dict(closed=closed, pred=ans, correct=closed and ans is not None and mnorm(ans) == gold_math(args.dataset, i))
    if mv_parse is not None:
        g = gold_raw.split("####")[-1].strip() if args.dataset.startswith("gsm8k") else gold_raw
        try: d["correct_mv"] = bool(closed and ans is not None and mv_verify(mv_parse("$" + g + "$"), mv_parse("$" + ans + "$")))
        except Exception: d["correct_mv"] = False
    return d


FULL = {}
if args.full_from:
    for l in open(args.full_from):
        r = json.loads(l); c = r["cfg"]
        assert all(c.get(x, 0) == cfg[x] for x in ("model", "dataset", "maxn", "ctx") + (() if os.environ.get("FULL_ANY_BATCH") else ("batch",))), f"full_from cfg mismatch: {c}"
        FULL[r["i"]] = r["res"]["full"]
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
for s in range(0, len(items), args.batch):
    chunk = items[s:s + args.batch]; P = [prompt(i) for i in chunk]; Tmax = max(len(p) for p in P) + args.maxn; Tmax = (min(Tmax, max(args.ctx, max(len(p) for p in P))) if args.ctx else Tmax) + 8   # nothing is written past --ctx
    res = {i: {} for i in chunk}
    for name, ck in ROWS:
        t0 = time.time()
        if name == "full" and FULL and all(i in FULL for i in chunk):
            for i in chunk: res[i]["full"] = FULL[i]
            continue
        dec = Decoder(lm, ck, k=args.k, W=args.W, B=len(chunk), Tmax=Tmax, graph=True, fast=True)
        outs = dec.generate_sparse_prefill(P, args.maxn, ctx=args.ctx or None)
        dynk = (dec.dyn_cnt / dec.dyn_tok.clamp_min(1)[:, None]).tolist() if name != "full" and hasattr(dec, "dyn_cnt") else None   # mean selected keys per token, per layer
        dynt = dec.dyn_tok.tolist() if dynk is not None else None
        del dec; torch.cuda.empty_cache()
        for b_, (i, o) in enumerate(zip(chunk, outs)):
            text = tok.decode(o); res[i][name] = dict(score(i, text), ngen=len(o), text=text)
            if dynk is not None: res[i][name]["dyn_keys"] = [round(v, 2) for v in dynk[b_]]; res[i][name]["dyn_tok"] = int(dynt[b_])
        print(f"batch {s // args.batch} {name}: {len(chunk)} problems, {sum(len(o) for o in outs)} tokens, {time.time() - t0:.0f}s", flush=True)
    with open(args.out, "a") as f:
        for i in chunk: f.write(json.dumps(dict(i=i, cfg=cfg, res=res[i])) + "\n")
summary(args.out)
