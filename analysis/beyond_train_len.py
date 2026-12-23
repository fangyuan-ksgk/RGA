"""Per row: outputs that finished thinking with more than --L generated tokens (beyond the training length), their count and
accuracy (= accuracy upon completion for long finishes). Reproduces agy's 2026-12-04 '8k-16k' stratum. Usage: jsonl [--L 8192]"""
import json, argparse
ap = argparse.ArgumentParser(); ap.add_argument("jsonl"); ap.add_argument("--L", type=int, default=8192); a = ap.parse_args()
L = [json.loads(l) for l in open(a.jsonl)]
for r in L[0]["res"]:
    y = [x["res"][r] for x in L if x["res"][r]["closed"] and x["res"][r]["ngen"] > a.L]
    print(f"{r:5} finished beyond {a.L}: {len(y):4d}  accuracy {sum(t['correct_mv'] for t in y) / max(1, len(y)):.3f}")
