"""GPT-2 (RoPE) language model with Softmax, LSSA or LSSAR attention, for training.

The model is the gym's fixed backbone (token embedding tied to the LM head, pre-LayerNorm
blocks with a 4x GELU(tanh) MLP, final LayerNorm; no positional embedding outside the
attention) with the attention sub-layer of every block taken from ``method/mixer.py``.
The evaluators in eval/ rebuild exactly this backbone themselves and take only the
attention sub-layer (mixer.py) and the weights from a submission, so the state-dict keys
here (``wte``, ``h.{i}.ln_1``, ``h.{i}.attn``, ``h.{i}.ln_2``, ``h.{i}.mlp.c_fc``,
``h.{i}.mlp.c_proj``, ``ln_f``, ``lm_head``) are the submission format.

"d6" is the paper's GPT-2-45M (appendix B.4; 6 layers, 8 heads, width 512, as in the
authors' train_gpt2.py) and the gym's fixed backbone size. "d12" (GPT-2-124M) is kept for
reference; the gym's evaluators only accept the d6 backbone.
"""

from __future__ import annotations

import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from method.mixer import build_mixer  # noqa: E402

VOCAB_SIZE = 50257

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
    attn_chunk_elems: int = 1 << 27

    def mixer_options(self) -> dict:
        return {"attn": self.attn, "n_head": self.n_head, "p_init": self.p_init, "learn_p": self.learn_p,
                "rope_base": self.rope_base, "attn_chunk_elems": self.attn_chunk_elems}


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd)
        self.c_proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd)
        self.c_proj.RESIDUAL_SCALE = True

    def forward(self, x):
        return self.c_proj(F.gelu(self.c_fc(x), approximate="tanh"))


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig, layer_idx: int):
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.n_embd)
        self.attn = build_mixer(cfg.n_embd, layer_idx, cfg.n_layer, cfg.mixer_options())
        self.ln_2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        x = x + self.drop(self.attn(self.ln_1(x)))
        x = x + self.drop(self.mlp(self.ln_2(x)))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.h = nn.ModuleList([Block(cfg, i) for i in range(cfg.n_layer)])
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
        x = self.drop(self.wte(idx))
        for block in self.h:
            x = block(x)
        return self.lm_head(self.ln_f(x))


def build_model(cfg_dict: dict) -> GPT:
    return GPT(GPTConfig(**cfg_dict))


def config_to_dict(cfg: GPTConfig) -> dict:
    return asdict(cfg)
