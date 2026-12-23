"""APIGen version of analysis/lcb_traces.py (2026-12-12). Original: build teacher-forcing traces from full attention's own LiveCodeBench outputs (for the indexer-error measurement on
real LCB code, agy's recommendation). Takes the 'full' row of an eval_sparse.py LCB jsonl (greedy, ctx 8192), keeps outputs that
closed </think>, in item order, up to --n. Trace = chat-template prompt ids (exactly as eval_sparse.py) + the generated text
re-tokenised (may differ from the generated tokens by a few BPE merges; it is full attention's text either way).
Saves {ids, P_prompt, dataset='apigen', i, key} like the phase-1 traces."""
import json, os, sys, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from transformers import AutoTokenizer
import apigen_data
ap = argparse.ArgumentParser(); ap.add_argument("jsonl"); ap.add_argument("out"); ap.add_argument("--n", type=int, default=20)
ap.add_argument("--max_len", type=int, default=8192); a = ap.parse_args()
L = [json.loads(l) for l in open(a.jsonl)]; cfg = L[0]["cfg"]; assert cfg["dataset"] == "apigen"
tok = AutoTokenizer.from_pretrained(cfg["model"], local_files_only=True); ds = apigen_data.test(); os.makedirs(a.out, exist_ok=True)
n = 0
for x in sorted(L, key=lambda x: x["i"]):
    y = x["res"]["full"]
    if not y["closed"]: continue
    p = tok.apply_chat_template(apigen_data.messages(ds[x["i"]]), tools=apigen_data.tools(ds[x["i"]]), add_generation_prompt=True, enable_thinking=True)
    p = p["input_ids"] if hasattr(p, "keys") else p
    g = tok(y["text"], add_special_tokens=False)["input_ids"]
    ids = torch.tensor(p + g)[:a.max_len]
    torch.save(dict(ids=ids, P_prompt=len(p), dataset="apigen", i=x["i"], key=f"apigen/{x['i']}", correct=y.get("correct_mv", y["correct"])), f"{a.out}/apigen_{x['i']:05d}.pt")
    n += 1; print(x["i"], "P", len(p), "T", len(ids), "correct", y.get("correct_mv"), flush=True)
    if n >= a.n: break
