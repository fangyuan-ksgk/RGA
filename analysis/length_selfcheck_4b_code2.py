# Analysis run on 2026-12-01 (reported to the user before agy saw this code; agy then recomputed independently).
# Per-row length and self-check-phrase stats on problems closed by all 5 rows. NOTE: per-char rates are length-confounded (agy).
import json,re,statistics as st
rows=['full','RRC0','RRC1','DDC0','DDC1']
D={r:[] for r in rows}
for l in open('protocol/results/study4b/code2_lcb8k_A.jsonl'):
    x=json.loads(l)['res']
    for r in rows: D[r].append(x[r])
pat={'wait':r'\bWait\b','but':r'\bBut\b','altern':r'\bAlternatively\b','check':r'[Ll]et me (?:check|verify|test)','hmm':r'\bHmm\b'}
both=[i for i in range(1000) if all(D[r][i]['closed'] for r in rows)]
print('problems closed by all 5 rows:',len(both))
for r in rows:
    L=[D[r][i] for i in both]
    th=[t['text'].split('</think>')[0] for t in L]
    ng=st.mean(t['ngen'] for t in L)
    c={k:st.mean(len(re.findall(p,s))/max(1,len(s))*1e4 for s in th) for k,p in pat.items()}
    tl=st.mean(len(s) for s in th); post=st.mean(len(t['text'].split('</think>')[-1]) for t in L)
    print(f"{r:5} ngen {ng:6.0f} think_chars {tl:7.0f} answer_chars {post:5.0f} acc {sum(t['correct'] for t in L)/len(L):.3f} | per 10k chars: "+' '.join(f"{k} {v:.2f}" for k,v in c.items()))
for r in rows:
    print(r,'median ngen closed',st.median(t['ngen'] for t in D[r] if t['closed']))
