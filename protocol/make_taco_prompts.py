"""Step 7 data: code training prompts from TACO train (shards 0-2), in the LiveCodeBench prompt format (lcb.prompt).
Disjoint from the LCB test set: problems dated >= 2023-05-01 dropped (LCB v6 starts May 2023), and any problem sharing a
12-word shingle with an LCB problem dropped. Fixed shuffle (seed 0). Writes gsm/tacotrain_prompts.json {i: chat-rendered prompt}.
  ~/venv35/bin/python protocol/make_taco_prompts.py"""
import glob, json, os, random, re, sys
import pyarrow.parquet as pq, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lcb
from transformers import AutoTokenizer
df = pd.concat(pq.read_table(f, columns=["question", "starter_code", "source", "date"]).to_pandas()
               for f in sorted(glob.glob(os.path.expanduser("~/data/taco/ALL/train-0000[0-2]-of-00009.parquet"))))
n0 = len(df)
df = df[~(df.date.fillna("") >= "2023-05-01")]
def sh(t): w = re.findall(r"\w+", t.lower()); return {" ".join(w[i:i + 12]) for i in range(0, max(1, len(w) - 11))}
L = set().union(*(sh(e["question"]) for e in lcb.load()))
df = df[[not (sh(q) & L) for q in df.question]]
df = df[df.question.str.len().between(200, 6000)].drop_duplicates("question")
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")   # Qwen3-4B and -8B share the chat template and tokenizer
rows = df.to_dict("records"); random.Random(0).shuffle(rows)
out = {}
for i, r in enumerate(rows):
    e = dict(question=r["question"], starter=r["starter_code"] or "")
    out[i] = tok.apply_chat_template([{"role": "user", "content": lcb.prompt(e)}], add_generation_prompt=True, enable_thinking=True, tokenize=False)
json.dump(out, open("gsm/tacotrain_prompts.json", "w"))
print(f"TACO shards 0-2: {n0} -> {len(out)} prompts; sources {pd.Series([r['source'] for r in rows]).value_counts().to_dict()}")
