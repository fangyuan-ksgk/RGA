import functools
"""Shared answer scorers (math boxed, code unit tests, BFCL call match)."""
import json, os, re, subprocess, tempfile
from functools import lru_cache
from datasets import load_dataset
from huggingface_hub import hf_hub_download


def boxed(s):
    i = s.rfind("\\boxed{")
    if i < 0: return None
    j, d = i + 7, 1
    while j < len(s) and d:
        d += {"{": 1, "}": -1}.get(s[j], 0); j += 1
    return s[i + 7:j - 1] if d == 0 else None


def mnorm(a):
    if a is None: return None
    a = a.replace(" ", "").replace("\\left", "").replace("\\right", "").replace("\\!", "").replace("dfrac", "frac").replace("tfrac", "frac").replace("$", "").rstrip(".")
    a = re.sub(r"\\text\{(.*?)\}", r"\1", a).replace("{", "").replace("}", "").replace(",", "")
    try: return str(float(a))
    except ValueError: return a


@lru_cache(None)
@functools.lru_cache(None)
def G(ds):
    if ds == "mathheld":   # MATH problems NOT in MATH500 (PRM800K split of MATH train+test, 12k), fixed shuffle
        return load_dataset("nlile/hendrycks-MATH-benchmark", split="train").shuffle(seed=0)
    if ds == "gsm8k": return load_dataset("openai/gsm8k", "main")["test"]
    if ds == "gsm8ktrain": return load_dataset("openai/gsm8k", "main")["train"]   # training data only (7473)
    if ds == "math500": return load_dataset("HuggingFaceH4/MATH-500", split="test")
    if ds == "humaneval": return load_dataset("openai/openai_humaneval", split="test")
    if ds == "mbpp": return load_dataset("google-research-datasets/mbpp", "full")["test"]
    if ds == "bfcl":
        pa = hf_hub_download("gorilla-llm/Berkeley-Function-Calling-Leaderboard", "possible_answer/BFCL_v3_live_multiple.json", repo_type="dataset")
        return {json.loads(l)["id"]: json.loads(l)["ground_truth"] for l in open(pa)}


def gold_math(ds, i):
    e = G(ds)[i]
    return mnorm(e["answer"].split("####")[-1].strip()) if ds.startswith("gsm8k") else mnorm(e["answer"])


def run_py(code, timeout=15):
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.py"); open(p, "w").write(code)
        try: return subprocess.run(["python", "-I", p], cwd=d, capture_output=True, timeout=timeout).returncode == 0
        except subprocess.TimeoutExpired: return False


def bfcl_ok(t, gt):
    calls = []
    for m in re.findall(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", t, re.S):
        try: calls.append(json.loads(m))
        except Exception: return False
    if len(calls) != len(gt): return False
    for c, g in zip(calls, gt):
        (fname, allowed), = g.items()
        if c.get("name") != fname: return False
        a_ = c.get("arguments") or {}
        if isinstance(a_, str):
            try: a_ = json.loads(a_)
            except Exception: return False
        if any(k not in allowed for k in a_): return False
        for k, vals in allowed.items():
            if k not in a_:
                if "" not in vals: return False
                continue
            v = a_[k]
            if not any(v == a or (isinstance(a, str) and isinstance(v, str) and v.strip().lower() == a.strip().lower())
                       or (isinstance(a, (int, float)) and isinstance(v, (int, float)) and abs(v - a) < 1e-9) for a in vals):
                return False
    return True


def score_forced(ds, meta_or_i, out):
    """Score the continuation generated after the dataset's forced answer prefix."""
    if ds in ("gsm8k", "math500"):
        return mnorm(boxed("\\boxed{" + out)) == gold_math(ds, meta_or_i)
    if ds == "humaneval":
        e = G(ds)[meta_or_i["i"]]; code = out.split("```")[0]
        if f"def {e['entry_point']}" not in code: code = e["prompt"] + code
        return run_py(code + "\n\n" + e["test"] + f"\ncheck({e['entry_point']})\n")
    if ds == "mbpp":
        e = G(ds)[meta_or_i["i"]]; code = out.split("```")[0]
        return run_py(e["test_setup_code"] + "\n" + code + "\n" + "\n".join(e["test_list"]) + "\n")
    if ds == "bfcl":
        t = "<tool_call>\n" + out
        if "</tool_call>" not in t: t += "\n</tool_call>"
        return bfcl_ok(t, G(ds)[meta_or_i["id"]])


PREFIX = dict(gsm8k="</think>\n\nThe final answer is $\\boxed{", math500="</think>\n\nThe final answer is $\\boxed{",
              humaneval="</think>\n\n```python\n", mbpp="</think>\n\n```python\n", bfcl="</think>\n\n<tool_call>\n")
MAXN = dict(gsm8k=30, math500=40, humaneval=512, mbpp=384, bfcl=256)
STOPS = dict(gsm8k=(), math500=(), humaneval=("```",), mbpp=("```",), bfcl=("</tool_call>",))
