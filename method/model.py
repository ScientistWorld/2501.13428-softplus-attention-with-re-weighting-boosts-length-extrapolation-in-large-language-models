"""GPT-2 (RoPE) language model with Softmax, LSSA or LSSAR attention.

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

The same file is copied into each exported submission directory, where the gym's
evaluator calls ``load_model(submission_dir, device)``. It therefore has no imports
from the rest of the workspace.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB_SIZE = 50257

# Model sizes. "d6" is the paper's GPT-2-45M (appendix B.4; 6 layers, 8 heads,
# width 512, as in the authors' train_gpt2.py), "d12" is GPT-2-124M.
CONFIGS = {
    "d6": dict(n_layer=6, n_head=8, n_embd=512),
    "d12": dict(n_layer=12, n_head=12, n_embd=768),
}


@dataclass
class GPTConfig:
    attn: str = "lssar"  # softmax | lssa | lssar
    n_layer: int = 6
    n_head: int = 8
    n_embd: int = 512
    vocab_size: int = VOCAB_SIZE
    dropout: float = 0.1
    p_init: float = 15.0
    learn_p: bool = True
    rope_base: float = 10000.0
    # Inference only: LSSA/LSSAR attention rows are processed in chunks so that
    # long sequences fit in memory. Rows are independent, so this is exact.
    attn_chunk_elems: int = 1 << 27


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
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        assert cfg.attn in ("softmax", "lssa", "lssar"), cfg.attn
        self.cfg = cfg
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.c_proj.RESIDUAL_SCALE = True
        if cfg.attn == "lssar":
            p_raw = torch.full((cfg.n_head,), _inv_softplus(max(cfg.p_init - 1.0, 1e-4)))
            if cfg.learn_p:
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
        if self.cfg.attn == "lssar":
            offset = (rows >= 3).to(torch.float32).view(R, 1)  # O: zero for the first three rows
            g = F.relu(a * n - offset)
            # Row-max rescaling is invariant under the following l1-normalisation and
            # avoids overflow for large p (same as the authors' ReweightPowerRelu).
            g = g / g.amax(dim=-1, keepdim=True).detach().clamp_min(1e-8)
            g = torch.pow(g, self.p().view(1, -1, 1, 1))
            a = g / g.sum(dim=-1, keepdim=True).clamp_min(1e-12)  # second l1-normalisation
        return a

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        H, hd = self.n_head, self.head_dim
        q, k, v = self.c_attn(x).split(C, dim=2)
        q = q.view(B, T, H, hd).transpose(1, 2)
        k = k.view(B, T, H, hd).transpose(1, 2)
        v = v.view(B, T, H, hd).transpose(1, 2)
        q = apply_rope(q.float(), cos, sin)
        k = apply_rope(k.float(), cos, sin)
        if self.cfg.attn == "softmax":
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
                    rows_per_chunk = max(1, min(T, self.cfg.attn_chunk_elems // max(1, B * H * T)))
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


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd)
        self.c_proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd)
        self.c_proj.RESIDUAL_SCALE = True

    def forward(self, x):
        return self.c_proj(F.gelu(self.c_fc(x), approximate="tanh"))


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, cos, sin):
        x = x + self.drop(self.attn(self.ln_1(x), cos, sin))
        x = x + self.drop(self.mlp(self.ln_2(x)))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.h = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight  # tied, as in GPT-2
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            std = 0.02 / math.sqrt(2 * self.cfg.n_layer) if getattr(module, "RESIDUAL_SCALE", False) else 0.02
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """idx: (B, T) token ids -> logits (B, T, vocab)."""
        B, T = idx.shape
        cos, sin = rope_cos_sin(T, self.cfg.n_embd // self.cfg.n_head, self.cfg.rope_base, idx.device)
        x = self.drop(self.wte(idx))
        for block in self.h:
            x = block(x, cos, sin)
        return self.lm_head(self.ln_f(x))


def build_model(cfg_dict: dict) -> GPT:
    return GPT(GPTConfig(**cfg_dict))


class _InferenceWrapper(nn.Module):
    """What the gym's evaluator receives: (1, T) ids -> (1, T, vocab) float logits."""

    def __init__(self, model: GPT):
        super().__init__()
        self.model = model

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        dev = input_ids.device
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            logits = self.model(input_ids)
        return logits.float()


def load_model(submission_dir: str, device) -> nn.Module:
    """Evaluator entry point: rebuild the model from config.json + weights.pt."""
    d = Path(submission_dir)
    cfg = json.loads((d / "config.json").read_text())
    model = build_model(cfg["model"])
    state = torch.load(d / "weights.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.to(device).eval()
    return _InferenceWrapper(model).eval()


def config_to_dict(cfg: GPTConfig) -> dict:
    return asdict(cfg)
