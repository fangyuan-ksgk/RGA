"""Fixes the TACO-test item list before any model is evaluated. Two filters, both blind to model outputs:
 1) near-copies of a training prompt: more than 10% of the problem's 12-word runs, not counting boilerplate (runs found in >= 5 of the
    training prompts), occur in the TACO training prompts (gsm/tacotrain_prompts.json); and exact duplicate questions within the test split;
 2) gradable: of up to 10 of the problem's own reference solutions (first 10), at least half pass our scorer (taco_test.correct).
    This removes problems with several valid answers, broken tests, or tests too slow for Python.
Survivors are shuffled with seed 0. Writes gsm/tacotest_items.json {items, dropped, ref: {j: [passed, tried]}}.
  ~/venv35/bin/python protocol/make_taco_test.py"""
import json, os, random, re, sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import taco_test
R = taco_test.raw()
def sh(t): w = re.findall(r"\w+", t.lower()); return {" ".join(w[i:i + 12]) for i in range(0, max(1, len(w) - 11))}
C = Counter(x for p in json.load(open("gsm/tacotrain_prompts.json")).values() for x in sh(p))
drop, seen, frac = {}, set(), {}
for j, r in enumerate(R):
    s = {x for x in sh(r["question"]) if C[x] < 5}; frac[j] = sum(x in C for x in s) / max(1, len(s))
    if frac[j] > 0.1: drop[j] = "train_copy"
    elif r["question"].strip() in seen: drop[j] = "dup"
    seen.add(r["question"].strip())
print("copy/dup", Counter(drop.values()), "frac bins", Counter(min(9, int(10 * f)) for f in frac.values()), flush=True)
def ref(j):
    S = json.loads(R[j]["solutions"])[:10]; e = taco_test.as_item(R[j], j)
    return j, [sum(taco_test.correct(e, s) for s in S), len(S)]
taco_test.WORKERS = 4
with ThreadPoolExecutor(int(os.environ.get("NP", 12))) as ex:
    res = {}
    for n, (j, v) in enumerate(ex.map(ref, [j for j in range(len(R)) if j not in drop])):
        res[j] = v
        if n % 50 == 0: print(n, j, v, flush=True)
for j, (a, b) in res.items():
    if not b or 2 * a < b: drop[j] = "ungradable"
items = [j for j in range(len(R)) if j not in drop]; random.Random(0).shuffle(items)
json.dump(dict(items=items, dropped=drop, ref=res, overlap=frac), open(taco_test.ITEMS, "w"))
print("kept", len(items), Counter(drop.values()), "source", Counter(R[j]["source"] for j in items), "difficulty", Counter(R[j]["difficulty"] for j in items))
print("pass share of refs", Counter(round(a / b, 1) if b else None for a, b in res.values()))
