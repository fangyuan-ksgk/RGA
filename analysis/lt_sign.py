"""Paired sign tests over traces on held-out KL (analysis/indexer_error.py jsonl). usage: lt_sign.py file ref1,ref2"""
import json, sys, math
R = [json.loads(l) for l in open(sys.argv[1])]; refs = sys.argv[2].split(",")
for k in sorted({r["k"] for r in R}):
    X = [r["kl"] for r in R if r["k"] == k]; print(f"k={k} traces={len(X)}")
    for n in X[0]:
        s = f"  {n:5} mean {sum(x[n][0] for x in X) / len(X):.4f} median {sorted(x[n][0] for x in X)[len(X) // 2]:.4f}"
        for f in refs:
            if f == n: continue
            a = sum(x[n][0] < x[f][0] for x in X); b = sum(x[n][0] > x[f][0] for x in X); m = a + b
            s += f" | vs {f}: lower {a} higher {b} p={min(1, 2 * sum(math.comb(m, i) for i in range(min(a, b) + 1)) / 2 ** m):.2g}"
        print(s)
