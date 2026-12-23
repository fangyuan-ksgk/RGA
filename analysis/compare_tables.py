"""One RGA-vs-DSA accuracy table per model, from the v3 evals (W 64), stop-token-corrected files (*_eot.jsonl) where they exist.
Accuracy = mean over all seed rows present (RGA rows RR/RRA/RRC, DSA rows DD/DDA/DDC). Keys/layer = 1 sink + 64 window + selected."""
import glob, json, os, re
NAME = dict(gsm8k="GSM8K", mathheld="MATH", lcb="LiveCodeBench", apigen="APIGen")
for m in ("4b", "8b"):
    R = f"protocol/results/study{m}/"; rows = []
    for f in sorted(glob.glob(R + "*.jsonl")):
        b = os.path.basename(f)[:-6]
        if not re.match(r"(p2v3|sw3|apigen3|code3)_", b) or b.endswith("_eot"): continue
        e = R + b + "_eot.jsonl"; src = e if os.path.exists(e) else f
        D = [json.loads(l) for l in open(src)]; c = D[0]["cfg"]
        if len(D) != 1000: print("SKIP (unfinished)", src, len(D)); continue
        assert len({d["i"] for d in D}) == 1000 and c["W"] == 64
        kb = int(c["diag_env"].get("KBIG") or c["k"]); nb = len((c["diag_env"].get("KBIG_LAYERS") or "").split(",")) if c["diag_env"].get("KBIG_LAYERS") else 0
        keys = 65 + ((34 - nb) * c["k"] + nb * kb) / 34
        acc = {n: sum(d["res"][n].get("correct_mv", d["res"][n]["correct"]) for d in D) / 10 for n in D[0]["res"]}
        g = lambda p: {n: a for n, a in acc.items() if re.fullmatch(p + r"[AC]?\d", n)}
        r, d = g("RR"), g("DD"); mean = lambda x: sum(x.values()) / len(x) if x else float("nan")
        rows.append((NAME[c["dataset"]], keys, acc["full"], mean(r), mean(d), r, d, os.path.basename(src)))
    print(f"\n## {m}")
    for x in sorted(rows, key=lambda x: (x[0], -x[1])):
        print(f"{x[0]:14s} {x[1]:6.1f} full {x[2]:.1f} RGA {x[3]:.2f} DSA {x[4]:.2f} diff {x[3] - x[4]:+.2f}  {x[5]} {x[6]} {x[7]}")
