"""protocol/compare.py NAME 4b|8b -> paired table: variant vs full, vs ours (RGA online GA), vs DSA, on the frozen eval configs."""
import json, sys, os
from math import comb
os.chdir(os.path.expanduser("~/rga_evict"))
NAME, m = sys.argv[1], sys.argv[2]
G = "gsm/"
REFS = {  # tag -> (ours file, row, DSA file, row); full row is taken from the variant's own file (copied via --full_from)
 "4b": {"gsm_k112":      (G+"eval4b_L4k_l4_k112.jsonl", "L4", G+"eval4b_L4k_dsa_k112.jsonl", "DSA"),
        "math_k32kb256": (G+"evalmath4b_both_k32_kb256_9_20.jsonl", "L4", G+"evalmath4b_both_k32_kb256_9_20.jsonl", "DSA"),
        "math_k56kb128": (G+"evalmath4b_both_k56_kb128_9_20.jsonl", "L4", G+"evalmath4b_both_k56_kb128_9_20.jsonl", "DSA")},
 "8b": {"gsm_k16kb64":   (G+"eval8b_both_k16_kb64_9_20.jsonl", "L8", G+"eval8b_both_k16_kb64_9_20.jsonl", "DSA"),
        "math_k16kb64":  (G+"evalmath8b_both_k16_kb64_9_20.jsonl", "L8", G+"evalmath8b_both_k16_kb64_9_20.jsonl", "DSA")}}
def load(f, r): return {(d := json.loads(l))["i"]: d["res"][r]["correct"] for l in open(f)}
def sign(a, b):
    w = sum(a[i] and not b[i] for i in a); l = sum(b[i] and not a[i] for i in a); n = w + l
    p = 1.0 if n == 0 else min(1, 2 * sum(comb(n, i) for i in range(min(w, l) + 1)) / 2 ** n)
    return f"{w}:{l} p={p:.2g}"
print(f"{'config':15} {'full':>6} {'variant':>8} {'ours':>6} {'DSA':>6}   variant-vs-full      variant-vs-ours      variant-vs-DSA")
for tag, (fo, ro, fd, rd) in REFS[m].items():
    fv = f"protocol/results/{NAME}_{m}_{tag}.jsonl"
    if not os.path.exists(fv): print(f"{tag:15} (missing {fv})"); continue
    v, full, o, d = load(fv, "V"), load(fv, "full"), load(fo, ro), load(fd, rd)
    if len(v) < 1000: print(f"{tag:15} (incomplete: {len(v)} items)"); continue
    acc = lambda x: f"{100 * sum(x.values()) / len(x):.1f}"
    print(f"{tag:15} {acc(full):>6} {acc(v):>8} {acc(o):>6} {acc(d):>6}   {sign(v, full):20} {sign(v, o):20} {sign(v, d):20}")
