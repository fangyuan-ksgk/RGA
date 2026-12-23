"""Summary of analysis/indexer_error.py output (2026-12-03). Per k:
1) KL(full||sparse) per token, mean over traces, per selector (rga = offline RGA, attn = attention-mass oracle, checkpoints).
2) Per checkpoint, recall of offline RGA's keys and of the attention-mass top-k, by layer group (L0..8, 9..20, 21..35 in model
   layer numbers): unweighted mean of per-(trace, layer) recalls.
3) What the indexers miss: of offline RGA's keys that the checkpoint does NOT select (pooled over traces, layers):
   share in the prompt, share by distance (query - key) bin, share that the attention-mass top-k (same state) also lacks.
4) Reference: offline RGA's own keys vs the attention-mass oracle's keys (the oracle-vs-oracle gap): same descriptors.
Usage: python analysis/indexer_error_summary.py analysis/indexer_error_4b_code.jsonl [--L0 2]"""
import json, sys, argparse, collections
ap = argparse.ArgumentParser(); ap.add_argument("jsonl"); ap.add_argument("--L0", type=int, default=2); a = ap.parse_args()
L = [json.loads(l) for l in open(a.jsonl)]
GROUPS = [("L2-8", range(2, 9)), ("L9-20", range(9, 21)), ("L21+", range(21, 100))]
BINS = ["d0", "d128", "d512", "d2048"]; BLAB = {"d0": "64-127", "d128": "128-511", "d512": "512-2047", "d2048": "2048+"}
for k in sorted({x["k"] for x in L}):
    X = [x for x in L if x["k"] == k]; names = list(X[0]["kl"].keys()); cks = list(X[0]["layers"].keys())
    BLAB["d0"] = f"{X[0]['W']}-127"   # agy: window-dependent label
    print(f"\n===== k={k}  traces={len(X)}  (W={X[0]['W']}; keys/layer = 1 + W + k)")
    print("KL per token (mean over traces): " + "  ".join(f"{n} {sum(x['kl'][n][0] for x in X) / len(X):.4f}" for n in names))
    print("KL, token-weighted:              " + "  ".join(f"{n} {sum(x['kl'][n][0] * x['n_pred'] for x in X) / sum(x['n_pred'] for x in X):.4f}" for n in names))
    print("argmax agreement:               " + "  ".join(f"{n} {sum(x['kl'][n][1] for x in X) / len(X):.4f}" for n in names))
    print(f"\nrecall of offline-RGA keys / of attention top-{k} keys, by layer group")
    for c in cks:
        cells = []
        for g, rg in GROUPS:
            js = [li - a.L0 for li in rg if 0 <= li - a.L0 < len(X[0]["layers"][c])]
            w = [(x["layers"][c][j]["recall_rga"], x["layers"][c][j]["missed"]) for x in X for j in js]
            ra = sum(x["layers"][c][j]["recall_attn"] for x in X for j in js) / max(1, len(X) * len(js))
            rr = sum(r for r, _ in w) / max(1, len(w))
            cells.append(f"{g} {rr:.3f}/{ra:.3f}")
        print(f"  {c:5} " + "   ".join(cells))
    def agg(ds):
        t = collections.Counter()
        for d in ds:
            if d and d.get("n"): t.update(d)
        return t
    def line(t, nl=None):
        n = max(1, t["n"]); return (f"(query,key) pairs per trace-layer {t['n'] / max(1, len(X)) / max(1, nl or len(X[0]['rga_vs_attn'])):7.0f} | prompt {t['prompt'] / n:.2f} | "
                                     + " ".join(f"{BLAB[b]} {t[b] / n:.2f}" for b in BINS) + f" | not in attn top-k {t['not_attn'] / n:.2f}")
    print("\noffline-RGA keys vs the attention-mass oracle (what RGA picks):")
    print("  R      " + line(agg(d for x in X for d in x["rga_vs_attn"])))
    print("offline-RGA keys MISSED by each checkpoint (all layers):")
    for c in cks: print(f"  {c:6} " + line(agg(p["missed"] for x in X for p in x["layers"][c])))
    Rall = agg(d for x in X for d in x["rga_vs_attn"])["n"]
    print("pair-weighted recall of offline-RGA keys (all layers): " + "  ".join(f"{c} {1 - agg(p['missed'] for x in X for p in x['layers'][c])['n'] / max(1, Rall):.3f}" for c in cks))
    mid = range(9 - a.L0, 21 - a.L0)
    print("middle layers 9-20 only (agy): R vs attention, then keys missed by each checkpoint")
    print("  R      " + line(agg(x["rga_vs_attn"][j] for x in X for j in mid), len(mid)))
    for c in cks: print(f"  {c:6} " + line(agg(x["layers"][c][j]["missed"] for x in X for j in mid), len(mid)))
