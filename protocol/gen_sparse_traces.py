"""On-policy data for the dynamic budget: regenerate the phase-2 training prompts with the SPARSE decoder itself
(env selects the config, e.g. DYN_PRICE / DYN_FLOOR), so the indexer can be trained on contexts its own selection produces.
Writes one .pt per trace in the rga2 trace format {ids, P_prompt, dataset, i} plus policy info.
  DYN_PRICE=5e-5 DYN_FLOOR=16 python protocol/gen_sparse_traces.py --src gsm/traces_4b_L4k --ckpt ckpt_idx/dyn/dyn_w16.pt --n 2000 --out gsm/traces_4b_dynw16"""
import argparse, glob, os, sys, time, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
torch._dynamo.config.cache_size_limit = 1024; torch._dynamo.config.accumulated_cache_size_limit = 4096
from rga2.model import FrozenLM
from rga2.decode import Decoder
ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--ckpt", required=True); ap.add_argument("--n", type=int, default=2000)
ap.add_argument("--out", required=True); ap.add_argument("--model", default="Qwen/Qwen3-4B"); ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--ctx", type=int, default=4096); ap.add_argument("--k", type=int, default=32); ap.add_argument("--W", type=int, default=16)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
pol = dict(ckpt=a.ckpt, k=a.k, W=a.W, env={e: os.environ[e] for e in ("DYN_PRICE", "DYN_FLOOR", "DYN_MID", "DYN_CAP", "KBIG", "KBIG_LAYERS") if os.environ.get(e)})
lm = FrozenLM(a.model); lm.fuse(compile_ops=True)
files = sorted(glob.glob(f"{a.src}/*.pt"), key=lambda f: int(f.rsplit("_", 1)[1][:-3]))[:a.n]
todo = [f for f in files if not os.path.exists(f"{a.out}/{os.path.basename(f)}")]
print(len(files), "prompts,", len(todo), "to do | policy", pol, flush=True)
for s in range(0, len(todo), a.batch):
    t0 = time.time(); ch = todo[s:s + a.batch]; ex = [torch.load(f, weights_only=False) for f in ch]; P = [e["ids"][:e["P_prompt"]] for e in ex]
    Tmax = min(max(len(p) for p in P) + a.ctx, a.ctx) + 8
    dec = Decoder(lm, a.ckpt, k=a.k, W=a.W, B=len(ch), Tmax=Tmax, graph=True, fast=True)
    outs = dec.generate_sparse_prefill(P, a.ctx, ctx=a.ctx)
    for f, e, p, o in zip(ch, ex, P, outs):
        torch.save(dict(ids=torch.cat([p, torch.tensor(o, dtype=p.dtype)]), P_prompt=e["P_prompt"], dataset=e["dataset"], i=e["i"], policy=pol), f"{a.out}/{os.path.basename(f)}")
    del dec; torch.cuda.empty_cache()
    print(f"{s + len(ch)}/{len(todo)} mean gen {sum(map(len, outs)) / len(outs):.0f} tok {time.time() - t0:.0f}s", flush=True)
