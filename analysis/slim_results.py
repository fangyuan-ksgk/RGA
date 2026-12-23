"""Per-item result files without the generated text: python analysis/slim_results.py SRC_ROOT DST_ROOT
Keeps every field of every row except the long 'text' strings; writes gzip jsonl. Raw files are in the GitHub release."""
import glob, gzip, json, os, sys
src, dst = sys.argv[1:3]
REF = ["gsm/eval4b_L4k_l4_k112.jsonl", "gsm/evalmath4b_L4k_k112.jsonl", "gsm/eval8b_L4k_d2_18.jsonl", "gsm/evalmath8b_L4k_l8_k112_kb512_9_20.jsonl"]
fs = [f[len(src) + 1:] for m in ("4b", "8b") for f in sorted(glob.glob(f"{src}/protocol/results/study{m}/*.jsonl"))] + REF
def strip(o):
    if isinstance(o, dict): return {k: strip(v) for k, v in o.items() if not (k == "text" or (isinstance(v, str) and len(v) > 2000))}
    return [strip(v) for v in o] if isinstance(o, list) else o
for f in fs:
    out = f"{dst}/{f.replace('protocol/results/', '')}.gz"; os.makedirs(os.path.dirname(out), exist_ok=True); n = 0
    with open(f"{src}/{f}") as i, gzip.open(out, "wt") as o:
        for l in i:
            try: r = json.loads(l)
            except json.JSONDecodeError: print("skipped partial last line in", f); continue
            if n: r.pop("cfg", None)   # cfg is the same on every row; kept on the first
            o.write(json.dumps(strip(r)) + "\n"); n += 1
    print(n, f)
