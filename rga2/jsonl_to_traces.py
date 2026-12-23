"""run_eval jsonl (full-cache generations) -> training-trace files for rga2.train (one .pt per problem):
{ids: prompt + generated tokens, truncated to --max_len; P_prompt; dataset; i}.
  python -m rga2.jsonl_to_traces gen.jsonl traces/dir --model Qwen/Qwen3-4B --max_len 2048"""
import argparse, json, os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from transformers import AutoTokenizer
from scorers import G
ap = argparse.ArgumentParser(); ap.add_argument("src"); ap.add_argument("out"); ap.add_argument("--model", required=True)
ap.add_argument("--max_len", type=int, default=2048); ap.add_argument("--min_gen", type=int, default=128); ap.add_argument("--limit", type=int, default=10 ** 9); ap.add_argument("--require_code", action="store_true", help="agy fix 4: keep only outputs that close </think>, contain a code block after it, and fit in --max_len untruncated")
ap.add_argument("--require_toolcall", action="store_true", help="APIGen (2026-12-12): keep only outputs that close </think>, contain a <tool_call> after it, finish by EOS and fit in --max_len untruncated")
ap.add_argument("--row", default="full", help="which row's text (eval_sparse files: e.g. an indexer row = on-policy sparse rollouts)")
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(a.model); os.makedirs(a.out, exist_ok=True); n = 0
for r in sorted(map(json.loads, open(a.src)), key=lambda r: r["i"]):
    if n >= a.limit: break
    ds = r.get("dataset") or r["cfg"]["dataset"]
    if ds in ("toolace", "tacotrain", "apigentrain"):                    # pre-rendered prompt text (same string vLLM was given)
        global TA
        if "TA" not in globals(): TA = json.load(open(f"gsm/{ds}_prompts.json"))
        p = torch.tensor(tok(TA[str(r["i"])], add_special_tokens=False)["input_ids"])
    else:
        data = G(ds)
        field = "question" if ds.startswith("gsm8k") else "problem"
        prob = data[r["i"]][field]
        msgs = [{"role": "user", "content": prob + "\nPut the final answer in \\boxed{}."}]
        p = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=True, return_tensors="pt")
        p = (p["input_ids"] if hasattr(p, "keys") else p)[0]
    g = torch.tensor(tok(r["res"][a.row]["text"], add_special_tokens=False)["input_ids"])
    if len(g) < a.min_gen: continue
    if a.require_code:
        txt = r["res"][a.row]["text"]
        import re   # same code-block rule as the LCB scorer (bench_extra.py); finished by EOS, untruncated
        if "</think>" not in txt or not re.findall(r"```(?:python|py|Python)?\n(.*?)```", txt.split("</think>")[-1], re.S) \
                or r["res"][a.row].get("finish", "stop") != "stop" or len(p) + len(g) > a.max_len: continue
    if a.require_toolcall:
        txt = r["res"][a.row]["text"]
        if "</think>" not in txt or "<tool_call>" not in txt.split("</think>")[-1] \
                or r["res"][a.row].get("finish", "stop") != "stop" or len(p) + len(g) > a.max_len: continue
    ids = torch.cat([p, g])[:a.max_len]
    torch.save(dict(ids=ids, P_prompt=len(p), dataset=ds, i=r["i"]), f"{a.out}/{ds}_{r['i']}.pt"); n += 1
print("wrote", n, "traces to", a.out)
