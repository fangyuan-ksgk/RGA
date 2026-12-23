"""APIGen failure breakdown (2026-12-17): for items full attention gets right but a row gets wrong, classify the row's answer after
</think>: unclosed / no parseable call / wrong set of function names / right names but wrong arguments (and, for those, whether a
wrong argument value is a string that occurs verbatim in the user query in gold form, i.e. a copying error).
Usage: python analysis/apigen_failures.py protocol/results/study4b/apigen3_k16kb64.jsonl"""
import json, re, sys, collections
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
import apigen_data as A
ds = A.test()
def calls(t):
    out = []
    for m in re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", t, re.S):
        try: c = json.loads(m); out.append((c["name"], c.get("arguments") or {}))
        except Exception: pass
    return out
L = [json.loads(l) for l in open(sys.argv[1])]
for row in [r for r in L[0]["res"] if r != "full"]:
    c = collections.Counter(); ex = []
    for x in L:
        f, y = x["res"]["full"], x["res"][row]
        if not f["correct"] or y["correct"]: continue
        e = ds[x["i"]]; gold = [(g["name"], g["arguments"]) for g in json.loads(e["answers"])]
        if not y["closed"]: c["unclosed"] += 1; continue
        got = calls(y["text"].split("</think>")[-1])
        if not got: c["no call"] += 1; continue
        if sorted(n for n, _ in got) != sorted(n for n, _ in gold): c["wrong names / count"] += 1; continue
        c["wrong args"] += 1
        bad = [(k, a.get(k), gv) for (n, a), (gn, ga) in zip(sorted(got, key=lambda z: z[0]), sorted(gold, key=lambda z: z[0]))
               for k, gv in ga.items() if str(a.get(k)).strip().lower() != str(gv).strip().lower()]
        if any(isinstance(gv, str) and gv.lower() in e["query"].lower() for _, _, gv in bad): c["  of which: gold string is in the query"] += 1
        if len(ex) < 4: ex.append((x["i"], bad[:2]))
    print(row, dict(c), "examples:", ex)
