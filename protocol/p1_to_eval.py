"""Phase-1 checkpoint (one shared indexer) -> per-layer checkpoint format read by eval_sparse (same state copied to every sparse layer).
  ~/venv35/bin/python protocol/p1_to_eval.py ckpt_idx/study4b/p1_rga.pt ckpt_idx/study4b/p1_rga_eval.pt --n_layers 36"""
import argparse, torch
ap = argparse.ArgumentParser(); ap.add_argument("src"); ap.add_argument("out"); ap.add_argument("--n_layers", type=int, required=True)
a = ap.parse_args()
p = torch.load(a.src, weights_only=False, map_location="cpu"); L0 = p["cfg"]["L0"]; segs = list(range(L0, a.n_layers))
torch.save(dict(cfg=p["cfg"], segs=segs, states=[p["state"]] * len(segs), p1_src=a.src), a.out)
print(a.out, len(segs), "layers")
