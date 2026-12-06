"""Token mixer (the attention sub-layer) for Softmax, LSSA and LSSAR attention.

This is the only model code a gym submission ships: the evaluator owns the rest of
the transformer (token embedding tied to the LM head, pre-LayerNorm blocks with a
4x GELU MLP, final LayerNorm; 6 layers, width 512) and calls

    build_mixer(n_embd, layer_idx, n_layer, options) -> nn.Module

once per layer. The returned module maps hidden states (B, T, n_embd) to (B, T, n_embd)
and must be causal. It receives no token ids and no positions (position t is index t
along T), so positional encoding (RoPE here) lives inside the mixer.

Follows the paper (arXiv 2501.13428, Sect. 2 and Algorithm 1) and the authors'
released training code (github.com/iminfine/freeattn, gpt2.py):

  Stage 1, LSSA (normalisation):
      q, k <- RoPE(q), RoPE(k);  q_i <- q_i/||q_i||_2,  k_i <- k_i/||k_i||_2
      S = (log d * log N) (x) q k^T          (N_ij = i, the number of attended tokens)
      A = Softplus(S) (x) M'                 (causal mask of ones on/below the diagonal)
      A_i <- A_i / ||A_i||_1
  Stage 2, re-weighting (sharpening), LSSAR only:
      A <- ReLU(A (x) N - O)^p               (O = ones, zero for the first three rows)
      A_i <- A_i / ||A_i||_1
  p is a per-head parameter p = softplus(p_raw) + 1 initialised at 15, as in the
  released code ("--order 15 --learning 1"); ``learn_p=False`` keeps it fixed.

Self-contained (imports only torch): method/model.py uses it for training and
method/export_submission.py copies it into each submission directory.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_OPTIONS = {
    "attn": "lssar",        # softmax | lssa | lssar
    "n_head": 8,
    "p_init": 15.0,
    "learn_p": True,
    "rope_base": 10000.0,
    # Inference only: LSSA/LSSAR attention rows are processed in chunks so that long
    # sequences fit in memory. Rows are independent, so this is exact.
    "attn_chunk_elems": 1 << 27,
}


def rope_cos_sin(T: int, head_dim: int, base: float, device) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(T, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    rot = torch.cat([-x2, x1], dim=-1)
    return x * cos + rot * sin


def _inv_softplus(y: float) -> float:
    return y + math.log(-math.expm1(-y))


class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd: int, attn: str = "lssar", n_head: int = 8, p_init: float = 15.0,
                 learn_p: bool = True, rope_base: float = 10000.0, attn_chunk_elems: int = 1 << 27):
        super().__init__()
        assert n_embd % n_head == 0
        assert attn in ("softmax", "lssa", "lssar"), attn
        self.attn = attn
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.rope_base = rope_base
        self.attn_chunk_elems = attn_chunk_elems
        self.c_attn = nn.Linear(n_embd, 3 * n_embd)
        self.c_proj = nn.Linear(n_embd, n_embd)
        self.c_proj.RESIDUAL_SCALE = True
        if attn == "lssar":
            p_raw = torch.full((n_head,), _inv_softplus(max(p_init - 1.0, 1e-4)))
            if learn_p:
                self.p_raw = nn.Parameter(p_raw)
            else:
                self.register_buffer("p_raw", p_raw)

    def p(self) -> torch.Tensor:
        return F.softplus(self.p_raw.float()) + 1.0

    def _free_attn_probs(self, qn: torch.Tensor, kn: torch.Tensor, row0: int) -> torch.Tensor:
        """Attention rows [row0, row0 + R) over keys [0, row0 + R); fp32 throughout."""
        R, Tk = qn.shape[-2], kn.shape[-2]
        rows = torch.arange(row0, row0 + R, device=qn.device)
        n = (rows + 1).to(torch.float32).view(R, 1)  # N_ij = i (1-indexed row number)
        scores = torch.matmul(qn, kn.transpose(-2, -1))  # cosine similarities
        scores = scores * (torch.log(n) * math.log(self.head_dim))
        a = F.softplus(scores)
        causal = torch.arange(Tk, device=qn.device).view(1, Tk) <= rows.view(R, 1)
        a = a.masked_fill(~causal, 0.0)
        a = a / a.sum(dim=-1, keepdim=True).clamp_min(1e-12)  # first l1-normalisation
        if self.attn == "lssar":
            offset = (rows >= 3).to(torch.float32).view(R, 1)  # O: zero for the first three rows
            g = F.relu(a * n - offset)
            # Row-max rescaling is invariant under the following l1-normalisation and
            # avoids overflow for large p (same as the authors' ReweightPowerRelu).
            g = g / g.amax(dim=-1, keepdim=True).detach().clamp_min(1e-8)
            g = torch.pow(g, self.p().view(1, -1, 1, 1))
            a = g / g.sum(dim=-1, keepdim=True).clamp_min(1e-12)  # second l1-normalisation
        return a

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        H, hd = self.n_head, self.head_dim
        cos, sin = rope_cos_sin(T, hd, self.rope_base, x.device)
        q, k, v = self.c_attn(x).split(C, dim=2)
        q = q.view(B, T, H, hd).transpose(1, 2)
        k = k.view(B, T, H, hd).transpose(1, 2)
        v = v.view(B, T, H, hd).transpose(1, 2)
        q = apply_rope(q.float(), cos, sin)
        k = apply_rope(k.float(), cos, sin)
        if self.attn == "softmax":
            dt = v.dtype
            y = F.scaled_dot_product_attention(q.to(dt), k.to(dt), v, is_causal=True)
        else:
            with torch.autocast(device_type=x.device.type, enabled=False):
                qn = F.normalize(q, p=2.0, dim=-1)
                kn = F.normalize(k, p=2.0, dim=-1)
                vf = v.float()
                if torch.is_grad_enabled() and self.training:
                    y = torch.matmul(self._free_attn_probs(qn, kn, 0), vf)
                else:
                    rows_per_chunk = max(1, min(T, self.attn_chunk_elems // max(1, B * H * T)))
                    outs = []
                    for r0 in range(0, T, rows_per_chunk):
                        r1 = min(T, r0 + rows_per_chunk)
                        a = self._free_attn_probs(qn[:, :, r0:r1], kn[:, :, :r1], r0)
                        outs.append(torch.matmul(a, vf[:, :, :r1]))
                        del a
                    y = torch.cat(outs, dim=2)
            y = y.to(v.dtype)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)


def build_mixer(n_embd: int, layer_idx: int, n_layer: int, options: dict) -> nn.Module:
    """Gym entry point: the attention sub-layer of block ``layer_idx``."""
    opts = {**DEFAULT_OPTIONS, **{k: v for k, v in (options or {}).items() if k in DEFAULT_OPTIONS}}
    return CausalSelfAttention(n_embd, attn=opts["attn"], n_head=int(opts["n_head"]), p_init=float(opts["p_init"]),
                               learn_p=bool(opts["learn_p"]), rope_base=float(opts["rope_base"]),
                               attn_chunk_elems=int(opts["attn_chunk_elems"]))
