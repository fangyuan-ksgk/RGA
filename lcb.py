"""LiveCodeBench code_generation_lite (release v6: all 6 jsonl files, ~1055 problems, May 2023 - Apr 2025), fixed seed-0 shuffle.
Prompt = the official LCB generation prompt (starter-code format for LeetCode functional problems, stdin/stdout otherwise).
Scoring = the last ```python block after </think> must pass ALL public + private tests (LCB pass@1 semantics):
  stdin problems: python -I per test, 6 s per test, stdout compared token by token (floats to 1e-6, as LCB);
  functional problems: one subprocess runs Solution().<func_name>(*args) on every test (args = one JSON value per input line), 6 s per test.
Files: ~/data/lcb/test*.jsonl (huggingface livecodebench/code_generation_lite)."""
import base64, json, os, pickle, random, subprocess, tempfile, zlib, functools, glob

LCB_DIR = os.path.expanduser("~/data/lcb")
SYS = "You will be given a question (problem specification) and will generate a correct Python program that matches the specification and passes all tests.\n\n"
FMT_STDIN = ("### Format: Read the inputs from stdin solve the problem and write the answer to stdout (do not directly test on the sample inputs). "
             "Enclose your code within delimiters as follows. Ensure that when the python program runs, it reads the inputs, runs the algorithm and "
             "writes output to STDOUT.\n```python\n# YOUR CODE HERE\n```\n\n### Answer: (use the provided format with backticks)\n")
FMT_FUNC = "### Format: You will use the following starter code to write the solution to the problem and enclose your code within delimiters.\n```python\n{}\n```\n\n### Answer: (use the provided format with backticks)\n"


@functools.lru_cache(None)
def load():
    rows = []
    for f in sorted(glob.glob(f"{LCB_DIR}/test*.jsonl")):
        for l in open(f):
            e = json.loads(l)
            rows.append(dict(id=e["question_id"], platform=e["platform"], difficulty=e["difficulty"], date=e["contest_date"],
                             question=e["question_content"], starter=e["starter_code"], meta=e["metadata"],
                             public=e["public_test_cases"], private=e["private_test_cases"]))
    rows.sort(key=lambda r: r["id"]); random.Random(0).shuffle(rows)
    return rows


def prompt(e):
    fmt = FMT_FUNC.format(e["starter"]) if e["starter"].strip() else FMT_STDIN
    return SYS + "### Question:\n" + e["question"] + "\n\n" + fmt


def tests(e):
    pub = json.loads(e["public"])
    try: priv = json.loads(e["private"])
    except Exception: priv = json.loads(pickle.loads(zlib.decompress(base64.b64decode(e["private"].encode("utf-8")))))
    return pub + priv


def _same(a, b):
    ta, tb = a.split(), b.split()
    if ta == tb: return True
    if len(ta) != len(tb): return False
    for x, y in zip(ta, tb):
        if x == y: continue
        try:
            if abs(float(x) - float(y)) > 1e-6: return False
        except ValueError: return False
    return True


FUNC_RUNNER = r'''
import json, sys, signal
sys.setrecursionlimit(100000)
src = open(sys.argv[1]).read(); fn = sys.argv[2]; T = json.load(open(sys.argv[3]))
g = {"__name__": "lcb"}
exec("from typing import *\nimport math, collections, heapq, bisect, itertools, functools\nfrom collections import *\nfrom functools import *\nfrom itertools import *\nfrom heapq import *\nfrom bisect import *\n" + src, g)
def alarm(*a): raise TimeoutError()
signal.signal(signal.SIGALRM, alarm)
for t in T:
    args = [json.loads(x) for x in t["input"].split("\n") if x.strip()]
    signal.alarm(6)
    out = getattr(g["Solution"](), fn)(*args)
    signal.alarm(0)
    want = json.loads(t["output"])
    if isinstance(out, tuple): out = list(out)
    if out != want and not (isinstance(out, float) and isinstance(want, (int, float)) and abs(out - want) < 1e-6): sys.exit(1)
sys.exit(0)
'''


def correct(e, code):
    T = tests(e)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "s.py"); open(p, "w").write(code)
        if e["starter"].strip():
            fn = json.loads(e["meta"]).get("func_name")
            r = os.path.join(d, "run.py"); open(r, "w").write(FUNC_RUNNER)
            tf = os.path.join(d, "t.json"); json.dump(T, open(tf, "w"))
            try: return subprocess.run(["python", "-I", r, p, fn, tf], cwd=d, capture_output=True, timeout=6 * len(T) + 10).returncode == 0
            except subprocess.TimeoutExpired: return False
        for t in T:
            try: res = subprocess.run(["python", "-I", p], cwd=d, input=t["input"], capture_output=True, text=True, timeout=6)
            except subprocess.TimeoutExpired: return False
            if res.returncode != 0 or not _same(res.stdout, t["output"]): return False
        return True
