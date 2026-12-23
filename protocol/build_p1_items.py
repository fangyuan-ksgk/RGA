"""Plan step 1: fixed phase-1 item list (model-agnostic: Qwen3-4B and -8B share the chat template, checked below).
Writes protocol/data/p1_items.jsonl, one row per trace to generate:
  {key, source, pool, item, sample, temperature, seed, split, prompt}
Sources (equal parts, PER_SOURCE traces each; decisions D1 keep MATH500, D2 widen pools, repeat-sample only where short):
  gsm8k : GSM8K train items 4200-7472 (phase 2 uses 0-4199)          distinct items only
  math  : MATH500 (disjoint from MATH held-out test 0-999)              500 items x 3 samples
  code  : HumanEval (164) + MBPP all splits (974)                        1138 items, then 2nd samples
  bfcl  : BFCL v3 single-turn pool items 1000-2350 (eval bfcl1 = 0-999)  1351 items
Sample 0 is greedy (as the phase-2 traces); repeats use temperature 0.6 with seed = sample. Split is by ITEM (all samples of an
item land in the same split): 10% of each source's USED items -> val, fixed by a seeded shuffle.
  ~/venv35/bin/python protocol/build_p1_items.py"""
import json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from transformers import AutoTokenizer
from datasets import load_dataset
from scorers import G
import bfcl_data

PER_SOURCE = 1600            # >=1250 per source after the min-length filter; trimmed to equal counts at trace time
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "p1_items.jsonl")
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B"); tok8 = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
BOX = "\nPut the final answer in \\boxed{}."


def chat(content, tools=None):
    kw = dict(add_generation_prompt=True, enable_thinking=True, tokenize=False)
    a = tok.apply_chat_template([{"role": "user", "content": content}] if isinstance(content, str) else content, tools=tools, **kw)
    b = tok8.apply_chat_template([{"role": "user", "content": content}] if isinstance(content, str) else content, tools=tools, **kw)
    assert a == b, "4B and 8B chat templates differ"
    return a


def code_prompt(task):
    return ("Write a Python solution for the task below. Put the complete code in one ```python``` block.\n\n" + task)


pools = {}
gs = G("gsm8ktrain"); pools["gsm8k"] = [("gsm8ktrain", i, chat(gs[i]["question"] + BOX)) for i in range(4200, len(gs))]
m5 = G("math500"); pools["math"] = [("math500", i, chat(m5[i]["problem"] + BOX)) for i in range(len(m5))]
he = G("humaneval"); mb = load_dataset("google-research-datasets/mbpp", "full")
code = [("humaneval", i, chat(code_prompt(he[i]["prompt"]))) for i in range(len(he))]
for sp in ("train", "validation", "test", "prompt"):
    d = mb[sp]
    code += [(f"mbpp_{sp}", i, chat(code_prompt(d[i]["text"] + "\nYour code should pass this test:\n" + d[i]["test_list"][0]))) for i in range(len(d))]
pools["code"] = code
bp = bfcl_data.pool(); pools["bfcl"] = [("bfcl", i, chat(bp[i]["messages"], tools=bfcl_data.tools(bp[i]))) for i in range(1000, len(bp))]

rows = []
for src, items in pools.items():
    order = list(range(len(items))); random.Random(f"p1-{src}").shuffle(order)
    s = 0; picked = []
    while len(picked) < PER_SOURCE:                       # distinct items first, then further samples of the same items
        for j in order:
            if len(picked) >= PER_SOURCE: break
            picked.append((j, s))
        s += 1
    used = list(dict.fromkeys(j for j, _ in picked))      # distinct items actually used, in shuffled order
    nval = round(0.1 * len(used)); val = set(used[:nval])
    for j, s_ in picked:
        pool, item, prompt = items[j]
        rows.append(dict(key=f"{src}/{pool}/{item}/s{s_}", source=src, pool=pool, item=item, sample=s_,
                         temperature=0.0 if s_ == 0 else 0.6, seed=s_, split="val" if j in val else "train", prompt=prompt))
    print(f"{src:6} pool {len(items):5} items, used {len(used)}, {PER_SOURCE} traces, max sample index {s - 1}, val items {nval}")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
print("wrote", len(rows), "rows to", OUT, "| val rows", sum(r["split"] == "val" for r in rows))
