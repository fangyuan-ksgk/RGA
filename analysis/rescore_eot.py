"""Stop-token fix, post hoc (2026-12-17). rga2/model.py stops decoding only on <|im_end|> (config eos_token_id = 151645), but Qwen3's
generation_config.json lists eos_token_id = [151645 <|im_end|>, 151643 <|endoftext|>]: vLLM / HF generate stop on either. Some sparse
rows (mostly 4B RGA-trained indexers) end their answer with <|endoftext|>; our decoder kept generating past it.
Decoding is greedy and row-independent, so the tokens before the first <|endoftext|> are exactly what a decoder that stopped there
would have produced. This script cuts every row's text at its first <|endoftext|> (token kept, as a stop token is) and re-scores it
with the same scoring as eval_sparse.py score() (copied below; math via scorers + math-verify; apigen/bfcl1/bench_extra scorers).
Rows without <|endoftext|> are untouched. Writes <in>_eot.jsonl (same format, extra field eot_cut) -> eval_sparse.py --summary.
Limitation: a row cut this way also frees its context budget; for rows that hit --ctx/--maxn after the cut point nothing changes.
Usage: python analysis/rescore_eot.py protocol/results/study4b/sw3_gsm_k16kb64.jsonl [...]"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scorers import boxed, mnorm, gold_math, G
try:
    from math_verify import parse as mv_parse, verify as mv_verify
except Exception:
    mv_parse = None
EOT = "<|endoftext|>"
_DS = {}


def ds_of(name):
    if name not in _DS:
        if name == "bfcl1": import bfcl_data; _DS[name] = bfcl_data.pool()
        elif name == "apigen": import apigen_data; _DS[name] = apigen_data.test()
        elif name in ("mmlupro", "bbh", "code", "lcb", "tacotest", "ifeval"): import bench_extra; _DS[name] = bench_extra.load(name)
        else: _DS[name] = G(name)
    return _DS[name]


def score(dataset, i, text):   # == eval_sparse.py score()
    ds = ds_of(dataset)
    if dataset == "bfcl1":
        import bfcl_data; closed = "</think>" in text; ok = closed and bfcl_data.correct(text.split("</think>")[-1], ds[i]["gt"])
        return dict(closed=closed, pred=None, correct=ok, correct_mv=ok)
    if dataset == "apigen":
        import apigen_data; closed = "</think>" in text; ok = closed and apigen_data.correct(text.split("</think>")[-1], ds[i])
        return dict(closed=closed, pred=None, correct=ok, correct_mv=ok)
    if dataset in ("mmlupro", "bbh", "code", "lcb", "tacotest", "ifeval"):
        import bench_extra; closed = "</think>" in text; ok = closed and bench_extra.correct(dataset, ds[i], text.split("</think>")[-1])
        return dict(closed=closed, pred=None, correct=ok, correct_mv=ok)
    closed = "</think>" in text; ans = boxed(text.split("</think>")[-1]) if closed else None
    gold_raw = ds[i]["answer"]
    d = dict(closed=closed, pred=ans, correct=closed and ans is not None and mnorm(ans) == gold_math(dataset, i))
    if mv_parse is not None:
        g = gold_raw.split("####")[-1].strip() if dataset.startswith("gsm8k") else gold_raw
        try: d["correct_mv"] = bool(closed and ans is not None and mv_verify(mv_parse("$" + g + "$"), mv_parse("$" + ans + "$")))
        except Exception: d["correct_mv"] = False
    return d


for fn in sys.argv[1:]:
    out = fn[:-len(".jsonl")] + "_eot.jsonl"; ncut = {}
    with open(out, "w") as f:
        for l in open(fn):
            x = json.loads(l); dataset = x["cfg"]["dataset"]
            for r, y in x["res"].items():
                t = y.get("text", "")
                if EOT in t:
                    t = t[:t.index(EOT) + len(EOT)]
                    y.update(score(dataset, x["i"], t)); y["text"] = t; y["eot_cut"] = True; ncut[r] = ncut.get(r, 0) + 1
            f.write(json.dumps(x) + "\n")
    print(fn, "->", out, "rows cut:", ncut, flush=True)
