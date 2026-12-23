"""Summary of analysis/ness_test.py output (2026-12-21). Per k, pooled over traces.
Usage: python analysis/ness_summary.py analysis/ness_4b_apigen.jsonl"""
import json, sys
L = [json.loads(l) for l in open(sys.argv[1])]
for k in sorted({x["k"] for x in L}):
    X = [x for x in L if x["k"] == k]; n = len(X)
    print(f"\n===== k={k}  traces={n}  (keys/layer = 1 + W + k, W={X[0]['W']})")
    print("Part 2  KL(full||sparse) per token, mean over traces: " + "  ".join(f"{s} {sum(x['kl'][s] for x in X) / n:.4f}" for s in ("base", "S1", "S2", "S3")))
    w = sum(1 for x in X if x["kl"]["S2"] < 0.5 * x["kl"]["base"])
    print(f"        traces where S2 (disjoint from S1) removes > half of the base KL: {w}/{n};  S2 < 2 x S1: {sum(1 for x in X if x['kl']['S2'] < 2 * x['kl']['S1'])}/{n}")
    d = [sum(x["S2_dup_of_S1"][i] for x in X) for i in (0, 1)]
    print(f"        S2 keys whose token also occurs in S1 (same row): {d[0] / max(1, d[1]):.3f}")
    e = [sum(x["S1_emergent"][i] for x in X) for i in (0, 1)]; u = sum(x["S1_alone_useless"] for x in X)
    print(f"Part 3  S1 keys not in the round-0 top-{k} of -G0 (conditional): {e[0] / max(1, e[1]):.3f};  S1 keys with -G0 <= 0 (useless alone): {u / max(1, e[1]):.3f}")
    for c in X[0]["ck"]:
        m = sum(x["ck"][c]["missed"] for x in X); s = sum(x["ck"][c]["substituted"] for x in X); ch = sum(x["ck"][c]["chance"] for x in X)
        mo = sum(x["ck"][c]["missed_with_other_copy"] for x in X)
        re = sum(x["ck"][c]["recall_emergent"] for x in X) / n; rs = sum(x["ck"][c]["recall_standalone"] for x in X) / n
        print(f"  {c:5} Part 1: missed S1 keys with a same-token substitute picked: {s / max(1, m):.3f} (chance {ch / max(1, m):.3f}; missed keys that have another copy in the row: {mo / max(1, m):.3f})"
              f" | Part 3 recall: emergent {re:.3f}, standalone {rs:.3f}")
