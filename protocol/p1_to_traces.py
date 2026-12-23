"""Plan step 1: p1 generations -> rga2 training traces {ids, P_prompt, dataset, i, key}, truncated to --max_len, then trimmed to
equal parts per source: --n_train train and --n_val val traces per source (fixed key order, after the --min_gen filter).
Writes OUT/{train,val}/<n>.pt and OUT/manifest.json (every kept key, per-source counts, settings).
  ~/venv35/bin/python protocol/p1_to_traces.py protocol/data/p1_gen_4b.jsonl protocol/data/p1_traces_4b --model Qwen/Qwen3-4B"""
import argparse, json, os, random, sys, collections, torch
from transformers import AutoTokenizer
ap = argparse.ArgumentParser(); ap.add_argument("src"); ap.add_argument("out"); ap.add_argument("--model", required=True)
ap.add_argument("--items", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "p1_items.jsonl"))
ap.add_argument("--max_len", type=int, default=4096); ap.add_argument("--min_gen", type=int, default=128)
ap.add_argument("--n_train", type=int, default=1250); ap.add_argument("--n_val", type=int, default=125)
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(a.model)
items = {r["key"]: r for r in map(json.loads, open(a.items))}
gen = {r["key"]: r for r in map(json.loads, open(a.src))}
keys = [k for k in items if k in gen and gen[k]["ngen"] >= a.min_gen]          # items file order = fixed shuffled order
rng = random.Random(0); kept = collections.defaultdict(list)
for k in keys:
    r = items[k]; lst = kept[(r["source"], r["split"])]
    if len(lst) < (a.n_train if r["split"] == "train" else a.n_val): lst.append(k)
man = dict(model=a.model, max_len=a.max_len, min_gen=a.min_gen, src=a.src, counts={f"{s}/{sp}": len(v) for (s, sp), v in sorted(kept.items())},
           dropped_short=sum(gen[k]["ngen"] < a.min_gen for k in items if k in gen), missing=sum(k not in gen for k in items), keys={})
for sp in ("train", "val"):
    os.makedirs(f"{a.out}/{sp}", exist_ok=True); n = 0
    for (s, spl), ks in sorted(kept.items()):
        if spl != sp: continue
        for k in ks:
            p = torch.tensor(tok(items[k]["prompt"], add_special_tokens=False)["input_ids"])
            g = torch.tensor(tok(gen[k]["text"], add_special_tokens=False)["input_ids"])
            torch.save(dict(ids=torch.cat([p, g])[:a.max_len], P_prompt=len(p), dataset=s, i=n, key=k), f"{a.out}/{sp}/{s}_{n:05d}.pt"); n += 1
    man["keys"][sp] = [k for (s, spl), ks in sorted(kept.items()) if spl == sp for k in ks]
json.dump(man, open(f"{a.out}/manifest.json", "w"), indent=1)
print(json.dumps(man["counts"]), "dropped_short", man["dropped_short"], "missing", man["missing"])
