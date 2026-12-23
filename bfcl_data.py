"""BFCL v3 single-turn tool calling (AST-checked), for eval_sparse.py --dataset bfcl1.

Pool: simple, multiple, parallel, parallel_multiple, live_simple, live_multiple, live_parallel, live_parallel_multiple
(2351 items), fixed shuffle (seed 0); eval uses items 0-999. Prompt = Qwen3 chat template with tools=<functions>
(BFCL type "dict" -> "object"); the model answers with <tool_call>{"name", "arguments"}</tool_call> blocks after </think>.
Correct = the multiset of calls matches the ground truth (any order): same function names, no unknown arguments, every
required/listed argument equal to one of the allowed values (strings: case/space-insensitive; numbers: |a-b|<1e-9, int
accepted for float; lists element-wise; dicts recursively); an argument may be omitted only if "" is an allowed value.
This re-implements the core of BFCL's AST checker; it is not the official checker (no type coercion warnings etc.).
"""
import json, random, re, itertools
from huggingface_hub import hf_hub_download

CATS = ["simple", "multiple", "parallel", "parallel_multiple", "live_simple", "live_multiple", "live_parallel", "live_parallel_multiple"]
REPO = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"
_POOL = None


def pool():
    global _POOL
    if _POOL is None:
        P = []
        for c in CATS:
            q = [json.loads(l) for l in open(hf_hub_download(REPO, f"BFCL_v3_{c}.json", repo_type="dataset"))]
            a = {json.loads(l)["id"]: json.loads(l)["ground_truth"] for l in open(hf_hub_download(REPO, f"possible_answer/BFCL_v3_{c}.json", repo_type="dataset"))}
            P += [dict(id=e["id"], cat=c, messages=e["question"][0], functions=e["function"], gt=a[e["id"]]) for e in q if e["id"] in a]
        random.Random(0).shuffle(P); _POOL = P
    return _POOL


def _fix(x):
    if isinstance(x, dict): return {k: ("object" if k == "type" and v == "dict" else _fix(v)) for k, v in x.items()}
    if isinstance(x, list): return [_fix(v) for v in x]
    return x


def tools(e):
    return [{"type": "function", "function": _fix(f)} for f in e["functions"]]


def _eq(v, a):
    if isinstance(a, str): return isinstance(v, str) and v.strip().lower() == a.strip().lower()
    if isinstance(a, bool) or isinstance(v, bool): return v is a or v == a and type(v) == type(a)
    if isinstance(a, (int, float)): return isinstance(v, (int, float)) and abs(v - a) < 1e-9
    if isinstance(a, list): return isinstance(v, list) and len(v) == len(a) and all(_eq(x, y) for x, y in zip(v, a))
    if isinstance(a, dict): return isinstance(v, dict) and _args_ok(v, a)
    return v == a


def _allowed(v, vals):
    return any(_eq(v, a) for a in vals)


def _args_ok(args, allowed):
    if any(k not in allowed for k in args): return False
    for k, vals in allowed.items():
        if not isinstance(vals, list): vals = [vals]
        if k not in args:
            if "" not in vals: return False
            continue
        if not _allowed(args[k], vals): return False
    return True


def _call_ok(c, g):
    (fname, allowed), = g.items()
    if c.get("name") != fname: return False
    a = c.get("arguments") or {}
    if isinstance(a, str):
        try: a = json.loads(a)
        except Exception: return False
    return isinstance(a, dict) and _args_ok(a, allowed)


def parse_calls(text):
    calls = []
    for m in re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", text, re.S):
        try: c = json.loads(m)
        except Exception: return None
        if not isinstance(c, dict): return None
        calls.append(c)
    return calls


def correct(text, gt):
    calls = parse_calls(text)
    if calls is None or len(calls) != len(gt) or not calls: return False
    if len(gt) > 7: return all(_call_ok(c, g) for c, g in zip(calls, gt))
    return any(all(_call_ok(c, g) for c, g in zip(calls, perm)) for perm in itertools.permutations(gt))
