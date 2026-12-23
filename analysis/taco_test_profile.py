"""Profile of the TACO test split (I/O format, sizes, overlap with the TACO training prompts and with LCB). Read-only."""
import json,os,re,collections,random,sys
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pyarrow.parquet as pq, pandas as pd, lcb
from collections import Counter
D=os.path.expanduser("~/data/taco/ALL/")
df=pq.read_table(D+"test-00000-of-00001.parquet").to_pandas(); print(len(df))
print(df.source.value_counts().to_dict(), df.difficulty.value_counts().to_dict()); print("date",df.date.fillna("").str[:4].value_counts().to_dict(),flush=True)
def sh(t): w=re.findall(r"\w+",t.lower()); return {" ".join(w[i:i+12]) for i in range(0,max(1,len(w)-11))}
P=json.load(open("gsm/tacotrain_prompts.json")); S=set().union(*(sh(p) for p in P.values())); L=set().union(*(sh(e["question"]) for e in lcb.load()))
T=[sh(q) for q in df.question]
print("test sharing shingle: with used train", sum(bool(t&S) for t in T), "LCB", sum(bool(t&L) for t in T))
c=Counter(x for t in T for x in (t&S)); print(c.most_common(12))
fr=[len(t&S)/len(t) for t in T]; print("frac>.1",sum(f>.1 for f in fr),">.3",sum(f>.3 for f in fr),">.5",sum(f>.5 for f in fr))
print("dup q",df.question.duplicated().sum(),"qlen",df.question.str.len().describe().to_dict(),flush=True)
sys.set_int_max_str_digits(0)
n=Counter(); nt=[]; ex={}; bad=0; sz=[]
for i,r in df.iterrows():
    try: io=json.loads(r.input_output)
    except Exception as e: bad+=1; print("bad",i,repr(e)[:100]); continue
    k=("fn" if io.get("fn_name") else "stdin", bool((r.starter_code or "").strip()), type(io["inputs"][0]).__name__ if io["inputs"] else None, type(io["outputs"][0]).__name__ if io["outputs"] else None)
    n[k]+=1; ex.setdefault(k,(i,str(io)[:400],r.starter_code)); nt.append(len(io["inputs"])); sz.append(len(r.input_output))
print("bad",bad,n); print(pd.Series(nt).describe(percentiles=[.05,.1,.25,.5,.75,.9]).to_dict()); print("size",pd.Series(sz).describe().to_dict())
for k,v in ex.items(): print(k,v)
print("multi-answer hints", df.question.str.contains(r"(?:any of them|any one of|multiple (?:answers|solutions|correct)|print any|output any|any valid|any order|if there are several|interactive)",case=False).sum())
print("img",df.question.str.contains(r"<image>|\[Image|!\[",case=False).sum()); print("nsol",Counter(min(5,len(json.loads(s))) for s in df.solutions))
