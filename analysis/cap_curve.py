"""Secondary metrics from an eval_sparse.py LCB jsonl (no GPU). Written 2026-12-02; v2 after agy's review.
1) Accuracy as if the total-context cap (prompt + generated, as eval_sparse.py --ctx) were C. Decoding is greedy, so a run capped
   at C produces the same first tokens. A response counts as correct at C iff it is correct under the original cap AND
   prompt_len + tokens up to the end of the scored (last) code block after </think> <= C (agy: text after the code block may be cut
   without changing the score). Responses that were wrong or unclosed under the original cap stay wrong at smaller C.
   Rungs at or above the original --ctx are the original result. Paired sign test vs full at each C.
2) 'Both finished' diagnostic: items where full and the row both closed: full-only : row-only correct (post-treatment, secondary).
Token counts after </think> are re-tokenised from the decoded text (may differ from generation by a few tokens)."""
import json, re, argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from math import comb
from transformers import AutoTokenizer
import bench_extra
ap = argparse.ArgumentParser(); ap.add_argument("jsonl"); ap.add_argument("--caps", default="3072,4096,5120,6144,7168,8192")
a = ap.parse_args()
def sign_p(x, y):
    n = x + y
    if n == 0: return 1.0
    k = min(x, y); return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
L = [json.loads(l) for l in open(a.jsonl)]; cfg = L[0]["cfg"]; assert cfg["dataset"] == "lcb"
tok = AutoTokenizer.from_pretrained(cfg["model"]); ds = bench_extra.load("lcb")
def plen(i):
    ids = tok.apply_chat_template([{"role": "user", "content": bench_extra.prompt("lcb", ds[i])}], add_generation_prompt=True, enable_thinking=True)
    return len(ids["input_ids"] if hasattr(ids, "keys") else ids)
rows = list(L[0]["res"].keys()); caps = [int(c) for c in a.caps.split(",")]
need = {}   # (i, row) -> total tokens needed for the scored code block to be complete (None if not correct)
for x in L:
    P = plen(x["i"])
    for r in rows:
        y = x["res"][r]
        if not (y["closed"] and y.get("correct_mv", y["correct"])): need[x["i"], r] = None; continue
        t = y["text"]; k = t.rindex("</think>") + len("</think>")
        ms = list(re.finditer(r"```(?:python|py|Python)?\n(.*?)```", t[k:], re.S))
        end = k + ms[-1].end() if ms else len(t)
        need[x["i"], r] = P + len(tok(t[:end], add_special_tokens=False)["input_ids"])
ctx0 = cfg.get("ctx") or 10**9
assert max(caps) <= ctx0, "caps above the original ctx are unobserved"
ok = lambda i, r, C: need[i, r] is not None and (C >= ctx0 or need[i, r] <= C)
I = [x["i"] for x in L]
print(f"{a.jsonl}: n={len(I)} model={cfg['model']} original ctx={cfg.get('ctx')} maxn={cfg['maxn']}")
print("ctx cap " + " ".join(f"{r:>24}" for r in rows))
for C in caps:
    cells = []
    for r in rows:
        acc = sum(ok(i, r, C) for i in I) / len(I)
        if r == "full": cells.append(f"{100*acc:5.1f}"); continue
        f_ = sum(ok(i, "full", C) and not ok(i, r, C) for i in I); g = sum(ok(i, r, C) and not ok(i, "full", C) for i in I)
        cells.append(f"{100*acc:5.1f} ({f_}:{g} p={sign_p(f_, g):.3g})")
    print(f"{C:7d} " + " ".join(f"{c:>24}" for c in cells))
print("\nboth finished (full and row closed at the original cap): n, full-only : row-only correct, p")
for r in rows:
    if r == "full": continue
    B = [x["res"] for x in L if x["res"]["full"]["closed"] and x["res"][r]["closed"]]
    cm = lambda y: y.get("correct_mv", y["correct"])
    f_ = sum(cm(y["full"]) and not cm(y[r]) for y in B); g = sum(cm(y[r]) and not cm(y["full"]) for y in B)
    print(f"{r:6} n={len(B)} {f_}:{g} p={sign_p(f_, g):.3g}")
