"""First failing test and reason for 2 reference solutions of a random sample of TACO-test rows where NO reference passed."""
import sys,os,json,subprocess,tempfile,random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import taco_test as t,lcb
sys.set_int_max_str_digits(0); R=t.raw(); ref=json.load(open("gsm/tacotest_items.json"))["ref"]
Z=[int(j) for j,(a,b) in ref.items() if a==0]; print("zero-pass by source",Counter(R[j]["source"] for j in Z),"tried",Counter(ref[str(j)][1] for j in Z))
def f(j):
    io=json.loads(R[j]["input_output"]); out=[]
    if io.get("fn_name"): return j,["function problem"]
    for s in json.loads(R[j]["solutions"])[:2]:
        with tempfile.TemporaryDirectory() as d:
            p=d+"/s.py"; open(p,"w").write(s); w="PASS"
            for n,(a,b) in enumerate(zip(io["inputs"],io["outputs"])):
                try: r=subprocess.run(t.LIM+["python","-I",p],cwd=d,input=t._s(a),capture_output=True,text=True,timeout=6)
                except subprocess.TimeoutExpired: w=f"TIMEOUT test {n}/{len(io['inputs'])}"; break
                if r.returncode: w=f"RC test {n} {r.stderr.strip().splitlines()[-1][:110] if r.stderr.strip() else ''}"; break
                if not lcb._same(r.stdout,t._s(b)): w=f"WRONG test {n} in {t._s(a)[:50]!r} got {r.stdout[:50]!r} want {t._s(b)[:50]!r}"; break
        out.append(w)
    return j,out
C=Counter()
with ThreadPoolExecutor(12) as ex:
    for j,o in ex.map(f,random.Random(1).sample(Z,40)):
        C[o[0].split()[0] if o else "none"]+=1; print(j,R[j]["source"],o,flush=True)
print(C)
