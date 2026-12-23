"""Summary of analysis/interaction_test.py: unweighted means over traces, per checkpoint and k; paired sign tests over traces."""
import json, sys, math
R = [json.loads(l) for l in open(sys.argv[1])]
mean = lambda v: sum(v) / len(v)
def sign(x, y):
    """traces where x < y (x better), x > y, two-sided exact sign-test p."""
    a = sum(p < q for p, q in zip(x, y)); b = sum(p > q for p, q in zip(x, y)); n = a + b
    p = min(1., 2 * sum(math.comb(n, i) for i in range(min(a, b) + 1)) / 2 ** n) if n else 1.
    return f"better {a} worse {b} p={p:.2g}"
for ck, k in sorted({(r["ck"], r["k"]) for r in R}):
    X = [r for r in R if (r["ck"], r["k"]) == (ck, k)]; own = [r["own"] for r in X]
    print(f"\n===== {ck} k={k} traces={len(X)}  KL own {mean(own):.4f}  swapped keys/row/layer {mean([r['n_swapped'] for r in X]):.1f}")
    print("A) swaps m: first-order predicted change | measured change | KL after | vs own")
    for m in X[0]["A"]:
        ac = [r["A"][m][1] for r in X]; print(f"  m={m:>3}  {mean([r['A'][m][0] for r in X]):+.4f} | {mean(ac):+.4f} | {mean(own) + mean(ac):.4f} | {sign(ac, [0.] * len(ac))}")
    b = {n: mean([r["B"][n][1] for r in X]) for n in X[0]["B"]}
    print(f"B) measured change, keys:   even {b['even']:+.4f} + odd {b['odd']:+.4f} = {b['even'] + b['odd']:+.4f}  vs together {b['all']:+.4f}")
    print(f"   measured change, layers: 2-8 {b['L2_8']:+.4f} + 9-20 {b['L9_20']:+.4f} + 21+ {b['L21p']:+.4f} = {b['L2_8'] + b['L9_20'] + b['L21p']:+.4f}  vs together {b['all']:+.4f}")
    rga = [r["own"] + r["A"][str(k)][1] for r in X]
    print("   check: KL own vs the gradient pass, max |diff| %.2g" % max(abs(r["own"] - r["own_grad_pass"]) for r in X))
    print("C) gumbel temperatures", [round(t, 3) for t in X[0]["temps"]], "keys changed/row/layer", [round(mean(c), 1) for c in zip(*[r["gumbel_changed"] for r in X])])
    for n in ("prop", "gumbel"):
        be = [r[n]["best"] for r in X]
        print(f"C) {n:6} assembled {mean(be):.4f} (vs own: {sign(be, own)}; vs full RGA swap: {sign(be, rga)}) | best single mask {mean([r[n]['single'] for r in X]):.4f}"
              f" | per-row minimum (biased) {mean([r[n]['promised'] for r in X]):.4f} | candidates {' '.join(f'{mean(c):.4f}' for c in zip(*[r[n]['cands'] for r in X]))}")
        print("          share of rows won by each candidate (first = own): " + " ".join(f"{mean(c):.2f}" for c in zip(*[[v / sum(r[n]["chosen"]) for v in r[n]["chosen"]] for r in X])))
