"""Thin functional view of a frozen Qwen3 model: per-layer attention pieces so that attention itself can be swapped
(gated attention for gate gradients, sparse attention for decoding). Only standard Qwen3 (full attention, GQA)."""
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


class FrozenLM:
    def __init__(self, name="Qwen/Qwen3-0.6B", device="cuda"):
        self.tok = AutoTokenizer.from_pretrained(name)
        self.hf = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(device).eval()
        self.hf.requires_grad_(False)
        c = self.hf.config
        self.layers = self.hf.model.layers
        self.n_layers = len(self.layers)
        self.H, self.Hk = c.num_attention_heads, c.num_key_value_heads
        self.D = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
        self.d_model = c.hidden_size
        self.inv_freq = self.hf.model.rotary_emb.inv_freq.float().to(device)
        im_end = self.tok.convert_tokens_to_ids("<|im_end|>")
        eos = c.eos_token_id if isinstance(c.eos_token_id, int) else c.eos_token_id[0]
        gc = getattr(self.hf, "generation_config", None); ge = getattr(gc, "eos_token_id", None) if gc is not None else None
        self.stop_ids = {im_end, eos} | set([ge] if isinstance(ge, int) else (ge or []))   # 2026-12-17: Qwen3 generation_config also stops on <|endoftext|> (151643), as vLLM/HF do

    def fuse(self, compile_ops=True):
        """Decode speed-up (same math): q/k/v and gate/up become one matmul each; the original nn.Linear weights
        become views into the fused matrices (no extra memory). Optionally torch.compile the elementwise pieces."""
        self.fused = []
        for layer in self.layers:
            a, m = layer.self_attn, layer.mlp
            Wqkv = torch.cat([a.q_proj.weight, a.k_proj.weight, a.v_proj.weight]).contiguous()
            Wgu = torch.cat([m.gate_proj.weight, m.up_proj.weight]).contiguous()
            nq, nk = a.q_proj.weight.shape[0], a.k_proj.weight.shape[0]; ng = m.gate_proj.weight.shape[0]
            a.q_proj.weight.data, a.k_proj.weight.data, a.v_proj.weight.data = Wqkv[:nq], Wqkv[nq:nq + nk], Wqkv[nq + nk:]
            m.gate_proj.weight.data, m.up_proj.weight.data = Wgu[:ng], Wgu[ng:]
            self.fused.append((Wqkv, Wgu, nq, nk, ng))
        eps = self.hf.config.rms_norm_eps
        def rms(x, w):
            xf = x.float(); return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype) * w
        def rope2(q, k, cos, sin):
            return self._rot(q, cos, sin), self._rot(k, cos, sin)
        def silu_mul(gu, ng):
            return torch.nn.functional.silu(gu[..., :ng]) * gu[..., ng:]
        def add_rms(x, o, w):                                               # residual add + next norm, one kernel
            x = x + o; return x, rms(x, w)
        H, Hk, D = self.H, self.Hk, self.D
        def qk(y, nq, nk, qw, kw, cos, sin):                                # split qkv, q/k RMSNorm, RoPE: one kernel set
            B, N = y.shape[0], y.shape[1]
            q = rms(y[..., :nq].view(B, N, H, D), qw).transpose(1, 2)
            k = rms(y[..., nq:nq + nk].view(B, N, Hk, D), kw).transpose(1, 2)
            v = y[..., nq + nk:].view(B, N, Hk, D).transpose(1, 2)
            return self._rot(q, cos, sin), self._rot(k, cos, sin), v
        feps = torch.finfo(torch.float32).eps
        def tail(x, d, w):                          # residual add, next layer's input norm, and plain RMS (indexer input)
            x = x + d; xf = x.float()
            return x, rms(x, w), (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + feps)).to(torch.bfloat16)
        c = (lambda f: torch.compile(f, dynamic=False, fullgraph=True)) if compile_ops else (lambda f: f)
        self._rms, self._rope2, self._silu_mul, self._add_rms = c(rms), c(rope2), c(silu_mul), c(add_rms)
        self._qk, self._tail = c(qk), c(tail)

    # positions -> (cos, sin), shape [..., D]
    def rope(self, pos):
        f = pos.float()[..., None] * self.inv_freq
        emb = torch.cat([f, f], -1)
        return emb.cos().to(torch.bfloat16), emb.sin().to(torch.bfloat16)

    @staticmethod
    def _rot(x, cos, sin):
        x1, x2 = x.chunk(2, -1)
        return x * cos + torch.cat([-x2, x1], -1) * sin

    def embed(self, ids):
        return self.hf.model.embed_tokens(ids)

    def qkv(self, li, x, cos, sin):
        """x [B, N, d_model] -> q [B, H, N, D], k, v [B, Hk, N, D] (RoPE applied). cos/sin broadcast to [B?, N, D]."""
        a, B, N = self.layers[li].self_attn, x.shape[0], x.shape[1]
        if getattr(self, "fused", None):
            Wqkv, _, nq, nk, _ = self.fused[li]
            y = self._rms(x, self.layers[li].input_layernorm.weight) @ Wqkv.T
            q = self._rms(y[..., :nq].view(B, N, self.H, self.D), a.q_norm.weight).transpose(1, 2)
            k = self._rms(y[..., nq:nq + nk].view(B, N, self.Hk, self.D), a.k_norm.weight).transpose(1, 2)
            v = y[..., nq + nk:].view(B, N, self.Hk, self.D).transpose(1, 2)
            q, k = self._rope2(q, k, cos.unsqueeze(-3), sin.unsqueeze(-3))
            return q, k, v
        h = self.layers[li].input_layernorm(x)
        q = a.q_norm(a.q_proj(h).view(B, N, self.H, self.D)).transpose(1, 2)
        k = a.k_norm(a.k_proj(h).view(B, N, self.Hk, self.D)).transpose(1, 2)
        v = a.v_proj(h).view(B, N, self.Hk, self.D).transpose(1, 2)
        cos, sin = cos.unsqueeze(-3), sin.unsqueeze(-3)                     # broadcast over heads
        return self._rot(q, cos, sin), self._rot(k, cos, sin), v

    def post(self, li, x, o):
        """attention output o [B, H, N, D] -> residual + MLP."""
        layer, B, N = self.layers[li], x.shape[0], x.shape[1]
        if getattr(self, "fused", None):
            _, Wgu, _, _, ng = self.fused[li]
            x, h = self._add_rms(x, layer.self_attn.o_proj(o.transpose(1, 2).reshape(B, N, -1)), layer.post_attention_layernorm.weight)
            return x + layer.mlp.down_proj(self._silu_mul(h @ Wgu.T, ng))
        x = x + layer.self_attn.o_proj(o.transpose(1, 2).reshape(B, N, -1))
        return x + layer.mlp(layer.post_attention_layernorm(x))

    def head(self, x):
        return self.hf.lm_head(self.hf.model.norm(x)).float()

    @torch.no_grad()
    def dense_pass(self, ids, keep_layers=()):
        """Teacher pass on one sequence. Returns final hidden [T, d] and {layer: hidden entering that layer [T, d]}."""
        T = len(ids); cos, sin = self.rope(torch.arange(T, device=ids.device))
        x, hs = self.embed(ids[None]), {}
        for li in range(self.n_layers):
            if li in keep_layers: hs[li] = x[0]
            q, k, v = self.qkv(li, x, cos, sin)
            x = self.post(li, x, F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True))
        return x[0], hs
