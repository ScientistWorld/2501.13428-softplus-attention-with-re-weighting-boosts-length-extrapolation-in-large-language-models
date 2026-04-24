"""
LSSAR: Length Scaled Softplus Attention with Re-weighting

A two-stage replacement for standard Softmax attention:
  Stage 1 (LSSA): Normalization via Softplus + l2-norm QK + dynamic scaling + l1-norm
  Stage 2: Re-weighting via ReLU^p sharpening + l1-norm

Paper: "Softplus Attention with Re-weighting Boosts Length Extrapolation in LLMs"
"""

import math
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
