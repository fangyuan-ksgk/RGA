"""TACO test split (BAAI/TACO, ALL/test, 1000 problems) as the in-distribution code benchmark for the TACO-trained indexers (user 2026-12-23).
Prompt = lcb.prompt (exactly what the TACO training prompts used). Item order and filtering are fixed in gsm/tacotest_items.json, written by
protocol/make_taco_test.py BEFORE any model is evaluated.
Correct = the last ```python block after </think> passes ALL tests of the problem (as LCB):
  stdin problems: python -I per test, 6 s per test, stdout compared token by token (lcb._same; floats to 1e-6);
                  a test given as a list of lines is joined with newlines;
  function problems (codewars): one subprocess calls fn_name(*args) on every test, 6 s per call. TACO stores the return value as [value].
Tests of one problem run in parallel (threads around subprocesses); the first failure cancels the rest."""
import functools, json, os, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
import lcb

PATH = os.path.expanduser("~/data/taco/ALL/test-00000-of-00001.parquet")
ITEMS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gsm/tacotest_items.json")
WORKERS = 8
LIM = ["prlimit", "--as=8589934592"]    # 8 GB address space per program

FUNC_RUNNER = r'''
import json, sys, signal
sys.setrecursionlimit(100000); sys.set_int_max_str_digits(0)
src = open(sys.argv[1]).read(); fn = sys.argv[2]; T = json.load(open(sys.argv[3]))
g = {"__name__": "taco"}
exec("from typing import *\nimport math, collections, heapq, bisect, itertools, functools, re, string\nfrom math import *\nfrom collections import *\nfrom functools import *\nfrom itertools import *\nfrom heapq import *\nfrom bisect import *\n" + src, g)
f = g[fn] if fn in g else getattr(g["Solution"](), fn)
def norm(x): return [norm(y) for y in x] if isinstance(x, (list, tuple)) else {str(k): norm(v) for k, v in x.items()} if isinstance(x, dict) else x
def num(x): return isinstance(x, (int, float)) and not isinstance(x, bool)
def same(a, b):
    if a == b: return True
    if isinstance(a, list) and isinstance(b, list): return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    try: return num(a) and num(b) and abs(a - b) < 1e-6
    except OverflowError: return False
def alarm(*a): raise TimeoutError()
signal.signal(signal.SIGALRM, alarm)
for a, want in T:
    signal.alarm(6); out = norm(f(*a)); signal.alarm(0)
    if not (same(out, want) or (isinstance(want, list) and len(want) == 1 and same(out, want[0]))): sys.exit(1)
open(sys.argv[4], "w").write("ok")
'''


@functools.lru_cache(None)
def raw():
    import pyarrow.parquet as pq
    return pq.read_table(PATH).to_pylist()


@functools.lru_cache(None)
def load():
    R = raw(); L = [as_item(R[j], j) for j in json.load(open(ITEMS))["items"]]
    for e in L: assert bool(e["starter"].strip()) == bool(json.loads(e["io"]).get("fn_name")), e["id"]    # prompt format == scoring mode
    return L


def as_item(r, j):
    return dict(id=j, question=r["question"], starter=r["starter_code"] or "", io=r["input_output"], source=r["source"], difficulty=r["difficulty"])


def _s(x): return "\n".join(map(str, x)) if isinstance(x, list) else str(x)


def correct(e, code):
    sys.set_int_max_str_digits(0)
    io = json.loads(e["io"])
    if not io["inputs"] or len(io["inputs"]) != len(io["outputs"]): return False    # no tests: nothing can pass
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "s.py"); open(p, "w").write(code)
        if io.get("fn_name"):
            r, tf, ok = (os.path.join(d, x) for x in ("run.py", "t.json", "ok")); open(r, "w").write(FUNC_RUNNER)
            json.dump(list(zip(io["inputs"], io["outputs"])), open(tf, "w"))
            try: rc = subprocess.run(LIM + ["python", "-I", r, p, io["fn_name"], tf, ok], cwd=d, stdin=subprocess.DEVNULL, capture_output=True, timeout=6 * len(io["inputs"]) + 10).returncode
            except subprocess.TimeoutExpired: return False
            return rc == 0 and os.path.exists(ok)    # 'ok' = every test reached (a program calling exit() early does not pass)

        bad = []
        def one(t):
            if bad: return
            try: res = subprocess.run(LIM + ["python", "-I", p], cwd=d, input=_s(t[0]).encode("utf-8", "surrogatepass"), capture_output=True, timeout=6)
            except subprocess.TimeoutExpired: bad.append(1); return
            if res.returncode != 0 or not lcb._same(res.stdout.decode("utf-8", "replace"), _s(t[1])): bad.append(1)
        with ThreadPoolExecutor(WORKERS) as ex: list(ex.map(one, zip(io["inputs"], io["outputs"])))
        return not bad
