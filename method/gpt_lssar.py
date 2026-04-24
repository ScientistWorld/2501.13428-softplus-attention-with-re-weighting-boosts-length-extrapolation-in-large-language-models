"""
GPT-2 model with LSSAR attention.
Replaces standard attention with LSSAR and uses RoPE positional embeddings.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from method.lssar_attention import LSSARAttentionFallback


class RoPE(nn.Module):
    """Rotary Position Embedding"""
    def __init__(self, dim: int, base: int = 10000):
        super().__init__()
        self.dim = dim
        self.base = base
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq)

    def forward(self, x: torch.Tensor, seq_len: int) -> torch.Tensor:
        """Apply RoPE to x and return rotated tensors."""
        # x: (batch, heads, seq, dim)
        t = torch.arange(seq_len, device=x.device).type_as(self.inv_freq)
        freqs = torch.einsum('i,j->ij', t, self.inv_freq)  # (seq, dim//2)
        emb = torch.cat([freqs, freqs], dim=-1)  # (seq, dim)
        cos = emb.cos().to(x.dtype)
        sin = emb.sin().to(x.dtype)
        return cos, sin

    @staticmethod
    def apply_rotary(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        """Apply rotation to Q and K tensors."""
        def rotate_half(x):
            x1, x2 = x[..., :x.shape[-1]//2], x[..., x.shape[-1]//2:]
            return torch.cat([-x2, x1], dim=-1)
        q = (q * cos) + (rotate_half(q) * sin)
        k = (k * cos) + (rotate_half(k) * sin)
        return q, k


class LSSARBlock(nn.Module):
    """Transformer block with LSSAR attention"""
    def __init__(self, d_model: int, n_heads: int, p: float = 15.0, resid_dropout: float = 0.1):
        super().__init__()
        self.attn_norm = nn.LayerNorm(d_model, eps=1e-5)
        self.attn = LSSARAttentionFallback(d_model, n_heads, p=p, causal=True, use_reweighting=True)
        self.ffn_norm = nn.LayerNorm(d_model, eps=1e-5)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model, bias=True),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model, bias=True),
            nn.Dropout(resid_dropout),
        )
        self.attn_dropout = nn.Dropout(resid_dropout)

    def forward(self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Pre-norm attention
        h = self.attn_norm(x)
        h = self.attn(h, attention_mask)
        h = self.attn_dropout(h)
        x = x + h

        # Pre-norm FFN
        h = self.ffn_norm(x)
        h = self.ffn(h)
        x = x + h
        return x


class LSSABlock(nn.Module):
    """Transformer block with stage-1-only LSSA attention."""

    def __init__(self, d_model: int, n_heads: int, resid_dropout: float = 0.1):
        super().__init__()
        self.attn_norm = nn.LayerNorm(d_model, eps=1e-5)
        self.attn = LSSARAttentionFallback(
            d_model,
            n_heads,
            p=1.0,
            causal=True,
            use_reweighting=False,
        )
        self.ffn_norm = nn.LayerNorm(d_model, eps=1e-5)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model, bias=True),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model, bias=True),
            nn.Dropout(resid_dropout),
        )
        self.attn_dropout = nn.Dropout(resid_dropout)

    def forward(self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.attn_norm(x)
        h = self.attn(h, attention_mask)
        h = self.attn_dropout(h)
        x = x + h

        h = self.ffn_norm(x)
        h = self.ffn(h)
        x = x + h
        return x


class RoPEGPTLSSAR(nn.Module):
    """
    GPT-2 style model with RoPE positional embeddings and LSSAR attention.
    Based on GPT-2-124M configuration but with RoPE instead of learned positional embeddings.
    """
    def __init__(
        self,
        vocab_size: int = 50257,
        context_len: int = 1024,
        n_layers: int = 12,
        n_heads: int = 12,
        d_model: int = 768,
        resid_dropout: float = 0.1,
        emb_dropout: float = 0.1,
        p: float = 15.0,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.context_len = context_len
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_model = d_model

        self.embed = nn.Embedding(vocab_size, d_model)
        self.rope = RoPE(d_model // n_heads)
        self.emb_dropout = nn.Dropout(emb_dropout)

        self.blocks = nn.ModuleList([
            LSSARBlock(d_model, n_heads, p=p, resid_dropout=resid_dropout)
            for _ in range(n_layers)
        ])

        self.ln_f = nn.LayerNorm(d_model, eps=1e-5)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # Tie weights
        self.lm_head.weight = self.embed.weight

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None) -> dict:
        """
        Args:
            idx: Input tokens (batch, seq_len)
            targets: Target tokens (batch, seq_len) for computing loss

        Returns:
            dict with 'logits' and optionally 'loss'
        """
        B, L = idx.shape
        device = idx.device

        # Token embeddings
        x = self.embed(idx)  # (B, L, d_model)
        x = self.emb_dropout(x)

        # Apply RoPE to Q and K projections inside each block
        # We need to pass rope info to attention; let's handle it at block level
        cos, sin = self.rope(x, L)

        # Store RoPE tensors for attention layers
        for block in self.blocks:
            block.attn._rope_cache = (cos, sin)

        # Transformer blocks
        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)
        logits = self.lm_head(x)  # (B, L, vocab_size)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, self.vocab_size),
                targets.reshape(-1),
                reduction='mean'
            )

        return {'logits': logits, 'loss': loss}

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0,
                 top_k: int = None) -> torch.Tensor:
        """Simple autoregressive generation."""
        for _ in range(max_new_tokens):
            # Crop context if needed
            idx_cond = idx[:, -self.context_len:]
            output = self(idx_cond)
            logits = output['logits'][:, -1, :] / temperature

            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')

            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, idx_next], dim=1)

        return idx


class RoPEMultiHeadAttention(nn.Module):
    """
    Standard RoPE attention (for baseline softmax model).
    This is used for the Softmax baseline to compare fairly.
    """
    def __init__(self, d_model: int, n_heads: int, causal: bool = True):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.causal = causal

        self.q_proj = nn.Linear(d_model, d_model, bias=True)
        self.k_proj = nn.Linear(d_model, d_model, bias=True)
        self.v_proj = nn.Linear(d_model, d_model, bias=True)
        self.o_proj = nn.Linear(d_model, d_model, bias=True)

        self.rope = RoPE(self.head_dim)
        self._rope_cache = None

    def forward(self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, L, _ = x.shape
        H = self.n_heads
        D = self.head_dim

        Q = self.q_proj(x).view(B, L, H, D).transpose(1, 2)
        K = self.k_proj(x).view(B, L, H, D).transpose(1, 2)
        V = self.v_proj(x).view(B, L, H, D).transpose(1, 2)

        # Apply RoPE
        if self._rope_cache is not None:
            cos, sin = self._rope_cache
            Q, K = RoPE.apply_rotary(Q, K, cos, sin)

        # Standard scaled dot-product attention
        scale = self.head_dim ** -0.5
        scores = torch.matmul(Q, K.transpose(-2, -1)) * scale

        if self.causal:
            causal_mask = torch.triu(
                torch.ones(L, L, device=x.device, dtype=scores.dtype), diagonal=1
            ).bool()
            scores = scores.masked_fill(causal_mask, float('-inf'))

        A = F.softmax(scores, dim=-1)
        out = torch.matmul(A, V)
        out = out.transpose(1, 2).contiguous().view(B, L, self.d_model)
        out = self.o_proj(out)
        return out


class SoftmaxBlock(nn.Module):
    """Transformer block with standard Softmax attention and RoPE (baseline)"""
    def __init__(self, d_model: int, n_heads: int, resid_dropout: float = 0.1):
        super().__init__()
        self.attn_norm = nn.LayerNorm(d_model, eps=1e-5)
        self.attn = RoPEMultiHeadAttention(d_model, n_heads, causal=True)
        self.ffn_norm = nn.LayerNorm(d_model, eps=1e-5)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model, bias=True),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model, bias=True),
            nn.Dropout(resid_dropout),
        )
        self.attn_dropout = nn.Dropout(resid_dropout)

    def forward(self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.attn_norm(x)
        h = self.attn(h, attention_mask)
        h = self.attn_dropout(h)
        x = x + h

        h = self.ffn_norm(x)
        h = self.ffn(h)
        x = x + h
        return x


class RoPEGPTSoftmax(nn.Module):
    """GPT-2 style model with RoPE and standard Softmax attention (baseline)"""
    def __init__(
        self,
        vocab_size: int = 50257,
        context_len: int = 1024,
        n_layers: int = 12,
        n_heads: int = 12,
        d_model: int = 768,
        resid_dropout: float = 0.1,
        emb_dropout: float = 0.1,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.context_len = context_len
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_model = d_model

        self.embed = nn.Embedding(vocab_size, d_model)
        self.rope = RoPE(d_model // n_heads)
        self.emb_dropout = nn.Dropout(emb_dropout)

        self.blocks = nn.ModuleList([
            SoftmaxBlock(d_model, n_heads, resid_dropout=resid_dropout)
            for _ in range(n_layers)
        ])

        self.ln_f = nn.LayerNorm(d_model, eps=1e-5)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None) -> dict:
        B, L = idx.shape

        x = self.embed(idx)
        x = self.emb_dropout(x)

        # Compute RoPE embeddings once
        cos, sin = self.rope(x, L)
        for block in self.blocks:
            block.attn._rope_cache = (cos, sin)

        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, self.vocab_size),
                targets.reshape(-1),
                reduction='mean'
            )

        return {'logits': logits, 'loss': loss}


class RoPEGPTLSSA(nn.Module):
    """GPT-2 style model with RoPE and stage-1-only LSSA attention."""

    def __init__(
        self,
        vocab_size: int = 50257,
        context_len: int = 1024,
        n_layers: int = 12,
        n_heads: int = 12,
        d_model: int = 768,
        resid_dropout: float = 0.1,
        emb_dropout: float = 0.1,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.context_len = context_len
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_model = d_model

        self.embed = nn.Embedding(vocab_size, d_model)
        self.rope = RoPE(d_model // n_heads)
        self.emb_dropout = nn.Dropout(emb_dropout)

        self.blocks = nn.ModuleList([
            LSSABlock(d_model, n_heads, resid_dropout=resid_dropout)
            for _ in range(n_layers)
        ])

        self.ln_f = nn.LayerNorm(d_model, eps=1e-5)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None) -> dict:
        _, L = idx.shape

        x = self.embed(idx)
        x = self.emb_dropout(x)

        cos, sin = self.rope(x, L)
        for block in self.blocks:
            block.attn._rope_cache = (cos, sin)

        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, self.vocab_size),
                targets.reshape(-1),
                reduction="mean",
            )

        return {"logits": logits, "loss": loss}


def create_model(model_type: str = 'lssar', p: float = 15.0,
                  vocab_size: int = 50257, context_len: int = 1024,
                  n_layers: int = 12, n_heads: int = 12, d_model: int = 768,
                  model_size: str = None):
    """
    Create a model with either LSSAR or Softmax attention.

    Args:
        model_type: 'lssar' or 'softmax'
        p: Power parameter for LSSAR sharpening
        vocab_size: Vocabulary size
        context_len: Maximum context length
        n_layers: Number of transformer layers (used if model_size not given)
        n_heads: Number of attention heads (used if model_size not given)
        d_model: Model dimension (used if model_size not given)
        model_size: 'gpt2-s', 'gpt2', or 'gpt2-xl' to use preset configs
    """
    if model_size is not None and model_size in MODEL_CONFIGS:
        cfg = MODEL_CONFIGS[model_size]
        n_layers = cfg['n_layers']
        n_heads = cfg['n_heads']
        d_model = cfg['d_model']

    if model_type == 'lssar':
        return RoPEGPTLSSAR(
            vocab_size=vocab_size, context_len=context_len,
            n_layers=n_layers, n_heads=n_heads, d_model=d_model,
            p=p
        )
    elif model_type == 'lssa':
        return RoPEGPTLSSA(
            vocab_size=vocab_size,
            context_len=context_len,
            n_layers=n_layers,
            n_heads=n_heads,
            d_model=d_model,
        )
    elif model_type == 'softmax':
        return RoPEGPTSoftmax(
            vocab_size=vocab_size, context_len=context_len,
            n_layers=n_layers, n_heads=n_heads, d_model=d_model
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")


# Model size configurations matching GPT-2 family
MODEL_CONFIGS = {
    'gpt2-s': dict(n_layers=6, n_heads=6, d_model=384),     # ~45M params
    'gpt2': dict(n_layers=12, n_heads=12, d_model=768),     # ~124M params
    'gpt2-xl': dict(n_layers=24, n_heads=16, d_model=1024), # ~355M params
}
