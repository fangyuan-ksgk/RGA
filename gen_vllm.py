"""Full-attention trace generation with vLLM (same prompts/greedy/maxn as rga2.run_eval --rows full), output jsonl
compatible with rga2.jsonl_to_traces: {i, dataset, res: {full: {text}}}. Used to shorten iteration time (trace gen step).
  ~/venv_vllm/bin/python gen_vllm.py --model Qwen/Qwen3-8B --dataset gsm8ktrain --items 0-4199 --maxn 2048 --out gsm/gen_8b_vllm.jsonl"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(); ap.add_argument("--model"); ap.add_argument("--dataset"); ap.add_argument("--items")
ap.add_argument("--maxn", type=int, default=2048); ap.add_argument("--ctx", type=int, help="cap prompt + generation at this many tokens (per-prompt max_tokens = min(maxn, ctx - prompt)); agy review: avoids generating past what --require_code keeps"); ap.add_argument("--out"); ap.add_argument("--gpu_mem", type=float, default=0.85); ap.add_argument("--max_seqs", type=int, default=256)
a = ap.parse_args()
from vllm import LLM, SamplingParams
try:
    if a.dataset in ("toolace", "tacotrain", "apigentrain"): raise ImportError
    from scorers import G; ds = G(a.dataset)
except ImportError:                                   # vLLM venv has no `datasets`: read problems dumped by the main venv
    ds = json.load(open({"toolace": "gsm/toolace_prompts.json", "tacotrain": "gsm/tacotrain_prompts.json", "apigentrain": "gsm/apigentrain_prompts.json"}.get(a.dataset, f"gsm/{a.dataset}_problems.json"))); ds = {int(k): v for k, v in ds.items()}
field = "question" if a.dataset.startswith("gsm8k") else "problem"
lo, hi = map(int, a.items.split("-")); items = list(range(lo, hi + 1))
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(a.model)
if a.dataset in ("toolace", "tacotrain", "apigentrain"): P = [ds[i] for i in items]   # pre-rendered chat prompts
else: P = [tok.apply_chat_template([{"role": "user", "content": ds[i][field] + "\nPut the final answer in \\boxed{}."}], add_generation_prompt=True, enable_thinking=True, tokenize=False) for i in items]
PLEN = [len(tok(p, add_special_tokens=False)["input_ids"]) for p in P]
MAXT = [min(a.maxn, a.ctx - n) if a.ctx else a.maxn for n in PLEN]
keep = [j for j, m in enumerate(MAXT) if m > 0]                    # prompts longer than --ctx are skipped
MML = max(PLEN[j] + MAXT[j] for j in keep) + 16                     # agy fix 4: was maxn + 512, which cut generation short for long prompts
llm = LLM(a.model, dtype="bfloat16", gpu_memory_utilization=a.gpu_mem, max_model_len=MML, seed=0, max_num_seqs=a.max_seqs)
print(f"max_model_len = {MML}; {len(items) - len(keep)} prompts longer than ctx skipped", flush=True)
t0 = time.time()
outs = llm.generate([P[j] for j in keep], [SamplingParams(temperature=0, max_tokens=MAXT[j]) for j in keep])
items = [items[j] for j in keep]
dt = time.time() - t0
with open(a.out, "w") as f:
    for i, o in zip(items, outs):
        f.write(json.dumps(dict(i=i, dataset=a.dataset, res=dict(full=dict(text=o.outputs[0].text, ngen=len(o.outputs[0].token_ids), finish=o.outputs[0].finish_reason)))) + "\n")
print(f"generated {len(items)} in {dt:.0f}s, {sum(len(o.outputs[0].token_ids) for o in outs)} tokens", flush=True)
