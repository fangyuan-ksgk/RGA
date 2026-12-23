"""phase-1 single indexer -> per-layer checkpoint (same weights in every sparse layer), optional k_mix branch at zero.
  python -m rga2.p1_to_layers p1.pt out.pt --L0 2 --n_layers 36 --k_mix"""
import sys, torch
from .indexer import Indexer
src, out = sys.argv[1], sys.argv[2]; L0 = int(sys.argv[sys.argv.index("--L0") + 1]); nL = int(sys.argv[sys.argv.index("--n_layers") + 1])
k_mix = "--k_mix" in sys.argv
ck = torch.load(src, weights_only=False, map_location="cpu"); c = dict(ck["cfg"]); c["k_mix"] = k_mix
net = Indexer(**{k: v for k, v in c.items() if k in ("d_model", "n_heads", "d", "rope_dims", "base", "key_layer", "k_mix")})
missing = net.load_state_dict(ck["state"], strict=False).missing_keys
if k_mix: torch.nn.init.zeros_(net.wk2.weight)                      # k_mix branch starts at zero
print("missing (new) params:", missing)
torch.save(dict(cfg=net.cfg, segs=list(range(L0, nL)), states=[net.state_dict() for _ in range(L0, nL)]), out)
