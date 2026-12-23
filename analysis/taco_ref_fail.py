"""Why do reference solutions fail our scorer? For given TACO-test rows: per reference solution, the first failing test and its reason."""
import sys,os,json,subprocess,tempfile,time
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import taco_test as t, lcb
sys.set_int_max_str_digits(0)
R=t.raw()
for j in map(int,sys.argv[1].split(",")):
    io=json.loads(R[j]["input_output"]); S=json.loads(R[j]["solutions"])[:10]; print("==",j,R[j]["source"],"tests",len(io["inputs"]),"fn",io.get("fn_name"),R[j]["question"][:150].replace("\n"," "))
    if io.get("fn_name"): print([t.correct(t.as_item(R[j],j),s) for s in S]); continue
    for si,s in enumerate(S):
        with tempfile.TemporaryDirectory() as d:
            p=d+"/s.py"; open(p,"w").write(s); why="PASS"
            for n,(a,b) in enumerate(zip(io["inputs"],io["outputs"])):
                t0=time.time()
                try: r=subprocess.run(t.LIM+["python","-I",p],cwd=d,input=t._s(a),capture_output=True,text=True,timeout=6)
                except subprocess.TimeoutExpired: why=f"test {n} TIMEOUT"; break
                if r.returncode: why=f"test {n} rc {r.returncode} {r.stderr.strip().splitlines()[-1][:120] if r.stderr.strip() else ''}"; break
                if not lcb._same(r.stdout,t._s(b)): why=f"test {n} WRONG in {t._s(a)[:60]!r} got {r.stdout[:60]!r} want {t._s(b)[:60]!r}"; break
        print("  sol",si,why)
