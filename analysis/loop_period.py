"""CPU diagnostic for verbatim loops in eval_sparse.py outputs (2026-12-02; agy reviews before use).
For each row: unclosed outputs whose last 120 chars occur earlier in the same text (agy's exact120 rule) are loops.
Loop period = distance (in tokens, re-tokenised) between the last two occurrences of that 120-char tail; it says how far back
the repeated copy is: <= W (16) means it is inside the always-kept window, more means only selected keys can see it.
Also: onset = token position of the first occurrence of the repeated tail, as a fraction of the output length."""
import json, sys, os, statistics as st
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from transformers import AutoTokenizer
f = sys.argv[1]; L = [json.loads(l) for l in open(f)]; tok = AutoTokenizer.from_pretrained(L[0]["cfg"]["model"], local_files_only=True); W = L[0]["cfg"]["W"]
ntok = lambda s: len(tok(s, add_special_tokens=False)["input_ids"])
for r in L[0]["res"]:
    per, ons, n_unc, nonc, cp3 = [], [], 0, 0, 0
    for x in L:
        y = x["res"][r]
        if y["closed"]: continue
        n_unc += 1; t = y["text"]; tail = t[-120:]
        occ = [i for i in range(len(t) - 120) if t.startswith(tail, i)]
        if not occ: continue
        a, b = occ[-1], len(t) - 120          # closest earlier occurrence (overlaps allowed -> minimal period) and the final tail
        k = min(a, b - a - 120)                # agy: verify the whole period repeated continuously (not one shared sentence)
        strict = (b - a <= 120) or t[a - k:a] == t[b - k:b]
        vt = 120
        while a - vt - 1 >= 0 and t[a - vt - 1] == t[b - vt - 1]: vt += 1      # verbatim tail length shared by the two copies
        if not (strict or len(occ) >= 2 or vt + 120 >= 250): nonc += 1; continue   # agy v2: strict, or >=3 copies, or >=250 verbatim chars
        per.append(ntok(t[a:b])); ons.append(ntok(t[:occ[0]]) / max(1, ntok(t))); cp3 += len(occ) >= 2
    if not per: print(f"{r:5} unclosed {n_unc} loops 0"); continue
    q = sorted(per)
    print(f"{r:5} unclosed {n_unc:4d} loops {len(per):4d} | period tokens median {st.median(per):6.0f} p10 {q[len(q)//10]:5d} p90 {q[9*len(q)//10]:6d} "
          f"| period <= W={W}: {sum(p <= W for p in per)} | >=3 copies {cp3} | not continuous (dropped) {nonc} | onset median {st.median(ons):.2f}")
