"""Plan step 1: generate the phase-1 corpus with vLLM from protocol/data/p1_items.jsonl (prompts pre-rendered).
Sample 0 greedy, repeats temperature 0.6 with per-request seed = sample. Resumable (skips keys already in --out).
  ~/venv_vllm/bin/python protocol/gen_p1.py --model Qwen/Qwen3-4B --out protocol/data/p1_gen_4b.jsonl"""
import argparse, json, os, time
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--items", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "p1_items.jsonl"))
ap.add_argument("--maxn", type=int, default=4096); ap.add_argument("--gpu_mem", type=float, default=0.85); ap.add_argument("--max_seqs", type=int, default=256)
a = ap.parse_args()
rows = [json.loads(l) for l in open(a.items)]
done = {json.loads(l)["key"] for l in open(a.out)} if os.path.exists(a.out) else set()
todo = [r for r in rows if r["key"] not in done]
print(f"{len(rows)} rows, {len(done)} done, {len(todo)} to generate", flush=True)
if todo:
    from vllm import LLM, SamplingParams
    llm = LLM(a.model, dtype="bfloat16", gpu_memory_utilization=a.gpu_mem, max_model_len=a.maxn + 2048, seed=0, max_num_seqs=a.max_seqs)
    sp = [SamplingParams(temperature=r["temperature"], seed=r["seed"] if r["temperature"] > 0 else None, max_tokens=a.maxn) for r in todo]
    t0 = time.time()
    for c in range(0, len(todo), 1024):                    # chunks so a crash loses at most one chunk
        outs = llm.generate([r["prompt"] for r in todo[c:c + 1024]], sp[c:c + 1024])
        with open(a.out, "a") as f:
            for r, o in zip(todo[c:c + 1024], outs):
                f.write(json.dumps(dict(key=r["key"], source=r["source"], split=r["split"], text=o.outputs[0].text,
                                        ngen=len(o.outputs[0].token_ids), finished=o.outputs[0].finish_reason == "stop")) + "\n")
        print(f"{c + len(outs)}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
