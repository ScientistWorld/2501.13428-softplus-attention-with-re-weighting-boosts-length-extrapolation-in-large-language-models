"""Legacy adapter: the pre-hardening method code (git 3eb5037: method/lssar_attention.py +
method/gpt_lssar.py, GPT-2-style LayerNorm, 6L/6H/384d "gpt2-s"), so checkpoints trained by
the redteam audit can be scored through the new evaluator interface."""
import math
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


def _row_l1_normalize(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    original_dtype = x.dtype
    x_float = x.float()
    denom = x_float.sum(dim=-1, keepdim=True).clamp_min(eps)
    return (x_float / denom).to(original_dtype)


def _stable_relu_power(x: torch.Tensor, p: float, eps: float = 1e-12) -> torch.Tensor:
    """
    Compute ReLU(x)^p in a numerically stable way.

    This preserves the paper's sharpening rule while avoiding overflow from
    directly materializing large positive values before the row-wise l1
    normalization that immediately follows.
    """
    x_pos = F.relu(x.float())
    positive = x_pos > 0
    log_weights = torch.where(
        positive,
        p * torch.log(x_pos.clamp_min(eps)),
        torch.full_like(x_pos, float("-inf")),
    )
    row_max = torch.amax(log_weights, dim=-1, keepdim=True)
    row_max = torch.where(torch.isfinite(row_max), row_max, torch.zeros_like(row_max))
    weights = torch.exp(log_weights - row_max)
    return torch.where(positive, weights, torch.zeros_like(weights)).to(x.dtype)


class LSSARAttention(nn.Module):
    """
    LSSAR attention mechanism.

    Stage 1 (LSSA - Normalization):
      - l2-normalize Q and K
      - Compute attention scores with dynamic scale (log d * log N)
      - Apply Softplus activation and causal mask
      - l1-normalize rows

    Stage 2 (Sharpening - Re-weighting):
      - Scale by token count N, subtract offset O (zeros in first 3 rows)
      - Apply ReLU^p
      - l1-normalize rows

    Args:
        d_model: Model dimension
        n_heads: Number of attention heads
        p: Power parameter for sharpening (default: 15)
        causal: Whether to use causal masking (default: True)
    """

    def __init__(self, d_model: int, n_heads: int, p: float = 15.0, causal: bool = True):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.p = p
        self.causal = causal

        # Projections for Q, K, V
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        # Keep the legacy module behavior aligned with the active fallback path.
        # `LSSARAttentionFallback` is the canonical implementation used by GPTLSSAR.

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch, seq_len, d_model)
            attention_mask: Optional attention mask (for padding), shape (batch, seq_len)

        Returns:
            Output tensor of shape (batch, seq_len, d_model)
        """
        B, L, _ = x.shape
        H = self.n_heads
        D = self.head_dim

        # Project to Q, K, V
        Q = self.q_proj(x).view(B, L, H, D).transpose(1, 2)  # (B, H, L, D)
        K = self.k_proj(x).view(B, L, H, D).transpose(1, 2)  # (B, H, L, D)
        V = self.v_proj(x).view(B, L, H, D).transpose(1, 2)  # (B, H, L, D)

        # Stage 1: LSSA (Length Scaled Softplus Attention)
        A = self._lssa(Q, K, V, attention_mask)

        # Stage 2: Sharpening (Re-weighting)
        A = self._sharpen(A)

        # Apply attention to values and reshape
        out = torch.matmul(A, V)  # (B, H, L, D)
        out = out.transpose(1, 2).contiguous().view(B, L, self.d_model)  # (B, L, D)
        out = self.o_proj(out)

        return out

    def _lssa(self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
              attention_mask: torch.Tensor = None) -> torch.Tensor:
        """
        Stage 1: Length Scaled Softplus Attention

        Args:
            Q, K, V: Query, Key, Value tensors of shape (B, H, L, D)
            attention_mask: Optional padding mask (B, L)

        Returns:
            Attention weights A of shape (B, H, L, L)
        """
        B, H, L, D = Q.shape

        # l2-normalize Q and K (cosine similarity)
        Q_norm = F.normalize(Q, p=2, dim=-1)  # (B, H, L, D)
        K_norm = F.normalize(K, p=2, dim=-1)  # (B, H, L, D)

        # Compute raw attention scores (no scale needed since Q,K are normalized)
        # Actually, we still need the scale factor. The paper uses (log d * log N) ⊗ QK^T
        # For the l2-normalized case, QK^T gives cosine similarity in [-1, 1]
        # The scale factor (log d * log N) adapts to sequence length

        # Compute log N matrix: N_ij = i (1-indexed row position)
        # So N = [[1,1,1,...], [1,2,3,...], [1,2,3,...], ...] for causal attention
        # We need N_ij = min(i+1, j+1) for the position of the key being attended to
        # Actually from the paper: N_ij = i (number of tokens attended to when computing row i)
        # For causal attention: row i attends to positions 0..i, so N_ij = i+1 for j <= i, 0 for j > i

        # The paper says N_ij = i, which means row i has token count = i (0-indexed)
        # For 1-indexed: row i (1-indexed) has token count = i
        # So in 0-indexed: row i has token count = i+1

        # Build the N matrix: N[i,j] = min(i+1, j+1) for causal (number of tokens from 0 to j for row i)
        # Actually let me re-read: "N is an L×L matrix where each element in row i is equal to i
        # (the number of tokens attended to in that row)"
        # This means: N_ij = i (for causal, row i attends to i+1 tokens: positions 0..i)
        # But then what does N_ij mean for j > i? For causal, those positions are masked anyway.
        # The paper masks with M' which is ones on and below diagonal, so for j > i (in 1-indexed),
        # those are above diagonal and get masked to 0.
        # So we can use N[i,j] = i+1 for j <= i, and 0 for j > i (after masking).

        # For simplicity, let's build N as a matrix where each row has the same value = row_index (0-indexed) + 1
        # But actually, looking at the equation: (log d * log N) ⊗ QK^T
        # This means element-wise multiplication. N should be the same size as QK^T (L×L)
        # N_ij = i (1-indexed row number, which equals number of tokens attended to)
        # In 0-indexed: N_ij = i+1 (for j <= i, i.e., causal positions)

        # Create N matrix: N[0,:] = 1, N[1,:] = 2, N[2,:] = 3, ...
        # But for j > i (above diagonal in causal), we mask these anyway.
        # So we can just create: N[i,j] = i+1 for all j, and let the mask zero out the upper triangle.

        # Actually, looking at the paper's Algorithm 1 step 3: "N_ij ← i"
        # This means N_ij depends only on row i, not on column j.
        # So N is a constant-per-row matrix.

        if not hasattr(self, '_n_matrix') or self._n_matrix.shape[-1] != L:
            # Build N matrix: N[i,j] = i+1 (1-indexed row position)
            # For 0-indexed: N[i,j] = i+1
            row_indices = torch.arange(1, L + 1, device=Q.device, dtype=Q.dtype)
            N = row_indices.unsqueeze(1).expand(L, L)  # (L, L), N[i,j] = i+1
            self._n_matrix = N

        N = self._n_matrix

        # Dynamic scale factor: log d_head * log N
        log_d = math.log(self.head_dim)
        scale = log_d * torch.log(N + 1e-8)  # (L, L), element-wise
        # Add small epsilon to avoid log(0)

        # Compute QK^T and apply scale
        scores = torch.matmul(Q_norm, K_norm.transpose(-2, -1))  # (B, H, L, L)
        scores = scores * scale.unsqueeze(0).unsqueeze(0)  # Broadcast scale

        # Apply Softplus
        A = F.softplus(scores)

        # Apply causal mask
        if self.causal:
            causal_mask = torch.tril(torch.ones(L, L, device=Q.device, dtype=Q.dtype), diagonal=0)
            A = A * causal_mask  # Zero out positions above diagonal

        # l1-normalize rows
        A = _row_l1_normalize(A)

        return A

    def _sharpen(self, A: torch.Tensor) -> torch.Tensor:
        """
        Stage 2: Sharpening via Re-weighting

        Args:
            A: Attention weights from Stage 1, shape (B, H, L, L)

        Returns:
            Sharpened attention weights, shape (B, H, L, L)
        """
        B, H, L, _ = A.shape

        # Build N matrix if needed: N[i,j] = i+1 (1-indexed row)
        if not hasattr(self, '_n_matrix'):
            row_indices = torch.arange(1, L + 1, device=A.device, dtype=A.dtype)
            N = row_indices.unsqueeze(1).expand(L, L)
            self._n_matrix = N
        N = self._n_matrix

        # Build offset matrix O: O_ij = 1 if i > 3 (1-indexed), else 0
        # 1-indexed: rows 1, 2, 3 get 0; rows 4+ get 1
        # 0-indexed: rows 0, 1, 2 get 0; rows 3+ get 1
        if not hasattr(self, '_offset_matrix') or self._offset_matrix.shape[-1] != L:
            row_indices_0 = torch.arange(L, device=A.device, dtype=A.dtype)
            O = (row_indices_0 > 2).to(A.dtype)  # 0 for first 3 rows, 1 for rest
            O = O.unsqueeze(1).expand(L, L)  # (L, L)
            self._offset_matrix = O
        O = self._offset_matrix

        # Shift and scale: A ⊗ N - O
        A_scaled = A * N.unsqueeze(0).unsqueeze(0) - O.unsqueeze(0).unsqueeze(0)

        # ReLU^p sharpening. Use a stable formulation because the row-wise
        # l1 normalization only depends on relative magnitudes.
        A_sharpened = _stable_relu_power(A_scaled, self.p)

        # l1-normalize rows
        A_sharpened = _row_l1_normalize(A_sharpened)

        return A_sharpened

    def _prep_n_matrices(self, L: int, device: torch.device, dtype: torch.dtype):
        """Pre-compute N and offset matrices for a given sequence length."""
        row_indices = torch.arange(1, L + 1, device=device, dtype=dtype)
        N = row_indices.unsqueeze(1).expand(L, L)  # (L, L), N[i,j] = i+1
        self._n_matrix = N

        row_indices_0 = torch.arange(L, device=device, dtype=dtype)
        O = (row_indices_0 > 2).to(dtype)  # 0 for first 3 rows, 1 for rest
        O = O.unsqueeze(1).expand(L, L)  # (L, L)
        self._offset_matrix = O


class LSSARAttentionFallback(nn.Module):
    """
    LSSAR attention with explicit state management (cleaner implementation).
    Stores N and O matrices as buffers so they move with the model to GPU/CPU.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        p: float = 15.0,
        causal: bool = True,
        use_reweighting: bool = True,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.p = p
        self.causal = causal
        self.use_reweighting = use_reweighting

        self.q_proj = nn.Linear(d_model, d_model, bias=True)
        self.k_proj = nn.Linear(d_model, d_model, bias=True)
        self.v_proj = nn.Linear(d_model, d_model, bias=True)
        self.o_proj = nn.Linear(d_model, d_model, bias=True)

        # These will be set during first forward pass
        self._n_matrix = None
        self._offset_matrix = None
        self._rope_cache = None  # Set by the parent model before forward()

    def _update_buffers(self, L: int):
        """Update N and offset matrices if sequence length changed."""
        device = self.q_proj.weight.device
        dtype = self.q_proj.weight.dtype

        if self._n_matrix is None or self._n_matrix.shape[-1] != L:
            row_indices = torch.arange(1, L + 1, device=device, dtype=dtype)
            self._n_matrix = row_indices.unsqueeze(1).expand(L, L)

            row_indices_0 = torch.arange(L, device=device, dtype=dtype)
            O = (row_indices_0 > 2).to(dtype)
            self._offset_matrix = O.unsqueeze(1).expand(L, L)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor = None) -> torch.Tensor:
        B, L, _ = x.shape
        H = self.n_heads
        D = self.head_dim

        # Project to Q, K, V
        Q = self.q_proj(x).view(B, L, H, D).transpose(1, 2)
        K = self.k_proj(x).view(B, L, H, D).transpose(1, 2)
        V = self.v_proj(x).view(B, L, H, D).transpose(1, 2)

        # Update buffers
        self._update_buffers(L)

        # Stage 1: LSSA
        A = self._lssa_stage(Q, K, L)

        # Stage 2 is enabled only for LSSAR. LSSA returns the stage-1
        # distribution directly after the row-wise l1 normalization.
        if self.use_reweighting:
            A = self._sharpen_stage(A, L)

        # Apply to values
        out = torch.matmul(A, V)
        out = out.transpose(1, 2).contiguous().view(B, L, self.d_model)
        out = self.o_proj(out)

        return out

    def _lssa_stage(self, Q: torch.Tensor, K: torch.Tensor, L: int) -> torch.Tensor:
        B, H, _, D = Q.shape

        # Apply RoPE rotation (paper uses RoPE instead of absolute positional embeddings)
        if self._rope_cache is not None:
            cos, sin = self._rope_cache
            Q = self._apply_rope(Q, cos, sin)
            K = self._apply_rope(K, cos, sin)

        # l2-normalize Q and K (cosine similarity)
        Q_norm = F.normalize(Q, p=2, dim=-1)
        K_norm = F.normalize(K, p=2, dim=-1)

        # Dynamic scale factor: log d * log N
        log_d = math.log(self.head_dim)
        log_N = torch.log(self._n_matrix.float() + 1e-8)
        scale = (log_d * log_N).to(Q_norm.dtype)  # (L, L)

        # Compute attention scores
        scores = torch.matmul(Q_norm, K_norm.transpose(-2, -1))  # (B, H, L, L)
        scores = scores * scale.unsqueeze(0).unsqueeze(0)

        # Softplus activation
        A = F.softplus(scores)

        # Causal mask: ones on and below diagonal, zeros above diagonal.
        if self.causal:
            causal = torch.tril(torch.ones(L, L, device=Q.device, dtype=Q.dtype), diagonal=0)
            A = A * causal

        # l1-normalize rows
        A = _row_l1_normalize(A)

        return A

    @staticmethod
    def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """Apply rotary position embedding to x. x shape: (B, H, L, D)."""
        # RoPE pairs adjacent dimensions: [d0, d1, d2, d3, ...] -> [-d3, d2, -d1, d0]
        x1 = x[..., : x.shape[-1] // 2]  # first half
        x2 = x[..., x.shape[-1] // 2:]  # second half
        rot_x = torch.cat([-x2, x1], dim=-1)
        return x * cos.unsqueeze(0).unsqueeze(0) + rot_x * sin.unsqueeze(0).unsqueeze(0)

    def _sharpen_stage(self, A: torch.Tensor, L: int) -> torch.Tensor:
        B, H, _, _ = A.shape

        # Scale by N, subtract offset
        A_scaled = A * self._n_matrix.unsqueeze(0).unsqueeze(0) - self._offset_matrix.unsqueeze(0).unsqueeze(0)

        # ReLU^p sharpening. Compute in a stable form before l1 normalization.
        A_sharpened = _stable_relu_power(A_scaled, self.p)

        # l1-normalize
        A_sharpened = _row_l1_normalize(A_sharpened)

        return A_sharpened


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


import json as _json
from pathlib import Path as _Path


class _Wrap(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    @torch.no_grad()
    def forward(self, input_ids):
        return self.m(input_ids)["logits"].float()


def load_model(submission_dir, device):
    d = _Path(submission_dir)
    cfg = _json.loads((d / "config.json").read_text())
    model = create_model(model_type=cfg["model_type"], model_size="gpt2-s", p=15.0)
    ck = torch.load(cfg["checkpoint"], map_location="cpu", weights_only=False)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    model.load_state_dict(sd)
    return _Wrap(model.to(device).eval()).eval()
