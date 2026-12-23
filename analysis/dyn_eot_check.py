"""Did the stop-token bug cause the dynamic-budget failures (2026-11-20..24, before the 12-17 fix)? Rescore every dyn MATH/GSM8K run with rows cut at the first <|endoftext|>."""
import glob,json,os,sys
sys.path.insert(0,"analysis"); sys.path.insert(0,".")
sys.argv=["x"]
src=open("analysis/rescore_eot.py").read(); src=src[:src.index("def main")] if "def main" in src else src[:src.rindex("\nfor f")]
exec(src)
def run(f,rows=None):
    D=[json.loads(l) for l in open(f)]
    if len(D)<1000: return
    for n in D[0]["res"]:
        if n=="full" or (rows and n not in rows): continue
        a=b=cut=0
        for d in D:
            y=d["res"][n]; t=y["text"]; a+=y.get("correct_mv",y["correct"])
            if EOT in t: cut+=1; y=score(d["cfg"]["dataset"],d["i"],t[:t.index(EOT)+len(EOT)])
            b+=y.get("correct_mv",y["correct"])
        r=D[0]["res"][n]; k=""
        if "dyn_keys" in r:
            T=sum(d["res"][n]["dyn_tok"] for d in D); k=17+sum(sum(d["res"][n]["dyn_keys"])/len(d["res"][n]["dyn_keys"])*d["res"][n]["dyn_tok"] for d in D)/T
        print(f"{os.path.basename(f):40s} {n:6s} keys {k if k=='' else round(k,1)}  before {a/10:.1f} after {b/10:.1f}  rows cut {cut}",flush=True)
for f in sorted(glob.glob("protocol/results/dyn/*.jsonl")): run(f)
for f in sorted(glob.glob("protocol/results/**/*.jsonl",recursive=True)):
    if "_eot" in f or "/dyn/" in f: continue
    try: d=json.loads(open(f).readline()); c=d["cfg"]
    except Exception: continue
    if c.get("W")==16 and "4B" in c["model"] and c["dataset"] in("mathheld",) and any("rr_s0" in str(v) or "dyn" in str(v) for v in c["rows"].values()): print("--",f,c["diag_env"],c["k"]); run(f,[n for n,v in c["rows"].items() if "rr_s0" in str(v) or "dyn" in str(v)])
