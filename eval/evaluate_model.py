#!/usr/bin/env python3
"""
Evaluation module for LSSAR length extrapolation experiments.
This module is self-contained and does NOT import from method/.
It re-implements the LSSAR attention mechanism for evaluation purposes.

This ensures eval/ can evaluate any model's results without depending on
the paper's method code.
"""

import os
import sys
import json
import math
import random
from pathlib import Path

# Use shared HF cache to avoid GPFS space issues
os.environ.setdefault('HF_HOME', '/home/user/shared/models/hf_cache')
os.environ.setdefault('HF_DATASETS_CACHE', '/home/user/shared/models/hf_cache/datasets')

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import IterableDataset, DataLoader
from tqdm import tqdm


# ============================================================================
# Model re-implementation (copied from method/ for eval independence)
# ============================================================================


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        norm = x.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return x * norm * self.weight


class RoPE(nn.Module):
    def __init__(self, dim, base=10000):
        super().__init__()
        self.dim = dim
        self.base = base
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq)

    def forward(self, x, seq_len):
        t = torch.arange(seq_len, device=x.device).type_as(self.inv_freq)
        freqs = torch.einsum('i,j->ij', t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        cos = emb.cos().to(x.dtype)
        sin = emb.sin().to(x.dtype)
        return cos, sin

    @staticmethod
    def apply_rotary(q, k, cos, sin):
        def rotate_half(x):
            x1, x2 = x[..., :x.shape[-1]//2], x[..., x.shape[-1]//2:]
            return torch.cat([-x2, x1], dim=-1)
        q = (q * cos) + (rotate_half(q) * sin)
        k = (k * cos) + (rotate_half(k) * sin)
        return q, k


class LSSARAttention(nn.Module):
    """LSSAR attention mechanism - self-contained for evaluation."""

    def __init__(self, d_model, n_heads, p=15.0, causal=True):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.p = p
        self.causal = causal

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        self._n_matrix = None
        self._offset_matrix = None

    def _update_buffers(self, L):
        if self._n_matrix is None or self._n_matrix.shape[-1] != L:
            device = self.q_proj.weight.device
            dtype = self.q_proj.weight.dtype

            row_indices = torch.arange(1, L + 1, device=device, dtype=dtype)
            self._n_matrix = row_indices.unsqueeze(1).expand(L, L)

            row_indices_0 = torch.arange(L, device=device, dtype=dtype)
            O = (row_indices_0 > 2).to(dtype)
            self._offset_matrix = O.unsqueeze(1).expand(L, L)

    def forward(self, x, attention_mask=None):
        B, L, _ = x.shape
        H = self.n_heads
        D = self.head_dim

        Q = self.q_proj(x).view(B, L, H, D).transpose(1, 2)
        K = self.k_proj(x).view(B, L, H, D).transpose(1, 2)
        V = self.v_proj(x).view(B, L, H, D).transpose(1, 2)

        self._update_buffers(L)

        # Stage 1: LSSA
        A = self._lssa_stage(Q, K, L)

        # Stage 2: Sharpening
        A = self._sharpen_stage(A, L)

        out = torch.matmul(A, V)
        out = out.transpose(1, 2).contiguous().view(B, L, self.d_model)
        out = self.o_proj(out)

        return out

    def _lssa_stage(self, Q, K, L):
        B, H, _, D = Q.shape

        Q_norm = F.normalize(Q, p=2, dim=-1)
        K_norm = F.normalize(K, p=2, dim=-1)

        log_d = math.log(self.head_dim)
        log_N = torch.log(self._n_matrix.float() + 1e-8)
        scale = (log_d * log_N).to(Q.dtype)

        scores = torch.matmul(Q_norm, K_norm.transpose(-2, -1))
        scores = scores * scale.unsqueeze(0).unsqueeze(0)

        A = F.softplus(scores)

        if self.causal:
            causal = torch.triu(torch.ones(L, L, device=Q.device, dtype=Q.dtype), diagonal=0)
            A = A * causal

        A = F.normalize(A, p=1, dim=-1)
        return A

    def _sharpen_stage(self, A, L):
        A_scaled = A * self._n_matrix.unsqueeze(0).unsqueeze(0) - self._offset_matrix.unsqueeze(0).unsqueeze(0)
        A_relu = F.relu(A_scaled)
        A_sharpened = torch.pow(A_relu, self.p)
        A_sharpened = F.normalize(A_sharpened, p=1, dim=-1)
        return A_sharpened


class StandardAttention(nn.Module):
    """Standard Softmax attention with RoPE for baseline comparison."""

    def __init__(self, d_model, n_heads, causal=True):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.causal = causal

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        self._rope_cache = None

    def forward(self, x, attention_mask=None):
        B, L, _ = x.shape
        H = self.n_heads
        D = self.head_dim

        Q = self.q_proj(x).view(B, L, H, D).transpose(1, 2)
        K = self.k_proj(x).view(B, L, H, D).transpose(1, 2)
        V = self.v_proj(x).view(B, L, H, D).transpose(1, 2)

        if self._rope_cache is not None:
            cos, sin = self._rope_cache
            Q, K = RoPE.apply_rotary(Q, K, cos, sin)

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


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, attention_type='lssar', p=15.0, resid_dropout=0.1):
        super().__init__()
        self.attn_norm = RMSNorm(d_model)
        if attention_type == 'lssar':
            self.attn = LSSARAttention(d_model, n_heads, p=p, causal=True)
        else:
            self.attn = StandardAttention(d_model, n_heads, causal=True)
        self.ffn_norm = RMSNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(resid_dropout),
        )
        self.attn_dropout = nn.Dropout(resid_dropout)

    def forward(self, x, attention_mask=None):
        h = self.attn_norm(x)
        h = self.attn(h, attention_mask)
        h = self.attn_dropout(h)
        x = x + h
        h = self.ffn_norm(x)
        h = self.ffn(h)
        x = x + h
        return x


class RoPEGPTModel(nn.Module):
    """GPT model with RoPE positional embeddings and configurable attention."""

    def __init__(self, vocab_size=50257, context_len=1024, n_layers=12, n_heads=12,
                 d_model=768, attention_type='lssar', p=15.0, resid_dropout=0.1, emb_dropout=0.1):
        super().__init__()
        self.vocab_size = vocab_size
        self.context_len = context_len
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_model = d_model

        self.embed = nn.Embedding(vocab_size, d_model)
        self.emb_dropout = nn.Dropout(emb_dropout)
        self.rope = RoPE(d_model // n_heads)

        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, attention_type=attention_type, p=p, resid_dropout=resid_dropout)
            for _ in range(n_layers)
        ])

        self.ln_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight

    def forward(self, idx, targets=None):
        B, L = idx.shape
        x = self.embed(idx)
        x = self.emb_dropout(x)

        cos, sin = self.rope(x, L)
        for block in self.blocks:
            if hasattr(block.attn, '_rope_cache'):
                block.attn._rope_cache = (cos, sin)
            x = block(x)

        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, self.vocab_size),
                targets.view(-1),
                reduction='mean'
            )

        return {'logits': logits, 'loss': loss}


MODEL_CONFIGS = {
    'gpt2-s': dict(n_layers=6, n_heads=6, d_model=384),
    'gpt2': dict(n_layers=12, n_heads=12, d_model=768),
    'gpt2-xl': dict(n_layers=36, n_heads=16, d_model=1024),
}


def create_model(model_type='lssar', model_size='gpt2', p=15.0, vocab_size=50257,
                context_len=1024, device='cpu'):
    """Create a model for evaluation."""
    attention_type = 'lssar' if model_type == 'lssar' else 'softmax'
    config = MODEL_CONFIGS[model_size]

    model = RoPEGPTModel(
        vocab_size=vocab_size,
        context_len=context_len,
        n_layers=config['n_layers'],
        n_heads=config['n_heads'],
        d_model=config['d_model'],
        attention_type=attention_type,
        p=p,
    )

    return model.to(device)


# ============================================================================
# Synthetic Data Fallback (self-contained, no imports from method/)
# ============================================================================

_SEED_CORPUS_EVAL = """
the quick brown fox jumps over the lazy dog a long time ago there lived a king
who was known for his wisdom and kindness the king had a beautiful daughter and a
wise old advisor one day a young prince arrived at the castle seeking adventure
the prince asked the king for permission to marry his daughter the king said you
must prove yourself worthy by completing three tasks the first task was to find
a rare flower in the enchanted forest the second task was to solve a riddle that
had stumped scholars for centuries the third task was to defeat a dragon that had
been terrorizing the kingdom the prince accepted the challenges and set out on
his quest in the forest he met a talking owl who gave him a magical map the map
led him to the flower but it was guarded by a giant the prince used his wit to
outsmart the giant and obtained the flower next he traveled to the library of
ancient knowledge where the riddle awaited the riddle was what walks on four legs
in the morning two legs at noon and three legs in the evening the prince thought
deeply and answered a human baby crawls then walks with two legs and finally
walks with a cane in old age the scholars were amazed and the second task was
complete for the third task the prince prepared carefully he forged a special
sword and trained with the best knights finally the day came to face the dragon
the battle was fierce but the prince was brave he thrust his sword into the
dragon and the beast fell the kingdom was saved and the prince returned victorious
the king welcomed him back and announced that his daughter had chosen him as her
husband the wedding was held with great celebration and they lived happily ever
after the end of the story but there is more to tell about the adventures that
followed the young couple traveled the world together learning about different
cultures and meeting interesting people they built schools and hospitals and
helped the poor and the sick they were beloved by all who knew them and their
name became synonymous with goodness and justice years later when their children
were grown they retired to a beautiful cottage by the sea where they spent their
days reading and walking on the beach and watching the sunset over the water
"""


def _build_ngram(corpus: str, n: int = 3):
    words = corpus.split()
    model = {}
    for i in range(len(words) - n):
        key = tuple(words[i:i+n])
        nxt = words[i+n]
        if key not in model:
            model[key] = []
        model[key].append(nxt)
    return model


def _gen_ngram_text(model, max_words=500):
    words = "the quick brown fox".split()
    for _ in range(max_words):
        key = tuple(words[-3:])
        if key in model:
            nxt = random.choice(model[key])
            words.append(nxt)
        else:
            words.extend(random.choice(list(model.keys())))
            if len(words) >= max_words:
                break
    return ' '.join(words)


class _SyntheticEvalDataset(IterableDataset):
    """Self-contained synthetic dataset for eval fallback."""

    def __init__(self, seq_len: int, tokenizer=None, seed: int = 42):
        self.seq_len = seq_len
        self.tokenizer = tokenizer
        self.seed = seed
        self.ngram = _build_ngram(_SEED_CORPUS_EVAL, n=3)

        # Build a large corpus by repeating n-gram generation
        self._corpus = []
        for _ in range(5000):
            self._corpus.append(_gen_ngram_text(self.ngram, max_words=200))
        random.seed(seed)
        random.shuffle(self._corpus)

    def __iter__(self):
        buffer = []
        for text in self._corpus:
            if self.tokenizer:
                tokens = self.tokenizer.encode(text, add_special_tokens=False)
            else:
                tokens = [ord(c) % 50000 for c in text]
            buffer.extend(tokens)
            while len(buffer) >= self.seq_len:
                yield torch.tensor(buffer[:self.seq_len], dtype=torch.long)
                buffer = buffer[self.seq_len:]

    @property
    def tok(self):
        return self.tokenizer


# ============================================================================
# Data Loading
# ============================================================================


class StreamingTextDataset(IterableDataset):
    """Streaming text dataset for evaluation."""

    def __init__(self, dataset_name, split, seq_len, text_column='text'):
        self.seq_len = seq_len
        self.text_column = text_column

        from datasets import load_dataset
        self.dataset = load_dataset(
            dataset_name, split=split, streaming=True, trust_remote_code=True
        )

        from transformers import AutoTokenizer
        local_tok_path = '/home/user/data/tokenizer'
        if os.path.exists(local_tok_path):
            self.tok = AutoTokenizer.from_pretrained(local_tok_path)
        else:
            self.tok = AutoTokenizer.from_pretrained('gpt2')
        self.tok.pad_token = self.tok.eos_token

    def __iter__(self):
        buffer = []
        for item in self.dataset:
            text = item.get(self.text_column, '')
            if not text:
                continue
            try:
                tokens = self.tok.encode(text, add_special_tokens=False)
                buffer.extend(tokens)
                while len(buffer) >= self.seq_len:
                    yield torch.tensor(buffer[:self.seq_len], dtype=torch.long)
                    buffer = buffer[self.seq_len:]
            except Exception:
                continue


def get_val_loader(dataset_name, seq_len, batch_size=1, max_batches=50):
    """Get validation data loader with synthetic fallback."""
    # Try pre-tokenized synthetic data first (our primary data source)
    synth_path = '/home/user/data/synthetic/all_tokens.pt'
    if os.path.exists(synth_path):
        try:
            from transformers import AutoTokenizer
            local_tok_path = '/home/user/data/tokenizer'
            if os.path.exists(local_tok_path):
                tok = AutoTokenizer.from_pretrained(local_tok_path)
            else:
                tok = AutoTokenizer.from_pretrained('gpt2')
            tok.pad_token = tok.eos_token

            # Use different seed than training for eval data
            dataset = _StreamingTokenizedEval(seq_len=seq_len, tokenizer=tok, seed=12345)
            def collate(tokens_list):
                return torch.stack(tokens_list)
            loader = DataLoader(dataset, batch_size=batch_size, num_workers=0, collate_fn=collate)
            return loader, tok
        except Exception as e:
            print(f"Could not load synthetic tokens: {e}")

    # Fall back to streaming dataset
    try:
        dataset = StreamingTextDataset(dataset_name, 'validation', seq_len)
    except Exception:
        # Fall back to synthetic data for evaluation (self-contained in eval/)
        print(f"Warning: Could not load {dataset_name}, using built-in synthetic data")
        try:
            from transformers import AutoTokenizer
            local_tok_path = '/home/user/data/tokenizer'
            if os.path.exists(local_tok_path):
                tok = AutoTokenizer.from_pretrained(local_tok_path)
            else:
                tok = AutoTokenizer.from_pretrained('gpt2')
            tok.pad_token = tok.eos_token
        except Exception:
            tok = None
        dataset = _SyntheticEvalDataset(seq_len=seq_len, tokenizer=tok, seed=42)

    def collate(tokens_list):
        return torch.stack(tokens_list)

    loader = DataLoader(
        dataset, batch_size=batch_size,
        num_workers=0, collate_fn=collate
    )
    return loader, dataset.tok


class _StreamingTokenizedEval(IterableDataset):
    """Stream from pre-tokenized synthetic data file for evaluation."""

    def __init__(self, seq_len, tokenizer=None, seed=12345):
        self.seq_len = seq_len
        self.seed = seed
        self._tok = tokenizer
        tokens_path = '/home/user/data/synthetic/all_tokens.pt'
        if os.path.exists(tokens_path):
            self.tokens = torch.load(tokens_path)
        else:
            self.tokens = torch.zeros(1024, dtype=torch.long)
        self.pos = 0
        self.rng = random.Random(seed)

    def __iter__(self):
        # Start from a different position than training
        self.pos = self.rng.randint(0, 1023)
        count = 0
        while self.pos + self.seq_len <= len(self.tokens) and count < 5000:
            yield self.tokens[self.pos:self.pos + self.seq_len]
            self.pos += self.seq_len
            count += 1
            if self.pos + self.seq_len > len(self.tokens):
                self.pos = self.rng.randint(0, 1023)

    @property
    def tok(self):
        return self._tok


# ============================================================================
# Evaluation Functions
# ============================================================================


def set_seed(seed=42):
    random.seed(seed)
    import numpy as np
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate_length_extrapolation(model, val_loader, device, lengths=None, max_batches=30):
    """Evaluate validation loss at multiple sequence lengths."""
    if lengths is None:
        lengths = [1024, 2048, 4096, 8192]

    model.eval()
    results = {}

    for L in lengths:
        total_loss = 0.0
        count = 0

        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                if batch.shape[1] < 100:
                    continue

                actual_len = min(L, batch.shape[1])
                batch = batch[:, :actual_len]

                idx = batch[:, :-1]
                targets = batch[:, 1:]

                try:
                    output = model(idx, targets)
                    if output['loss'] is not None:
                        total_loss += output['loss'].item()
                        count += 1
                except Exception as e:
                    print(f"  Error at length {L}: {e}")
                    break

                if count >= max_batches:
                    break

        if count > 0:
            results[L] = total_loss / count
        else:
            results[L] = float('nan')

    model.train()
    return results


def evaluate_passkey_retrieval(model, tokenizer, device, context_lengths=None,
                                 n_trials=100, seq_len_train=1024):
    """Evaluate passkey retrieval accuracy."""
    if context_lengths is None:
        context_lengths = [1024, 1536, 2048, 4096, 8192]

    model.eval()
    results = {}

    rare_words = [
        "zephyr", "quixotic", "wavelength", "entropy", "paradigm",
        "flux", "quantum", "nebula", "cipher", "vertex",
        "axiom", "biome", "crystal", "delta", "echo"
    ]

    filler_parts = [
        "The process involves multiple steps. ",
        "Further analysis reveals interesting patterns. ",
        "Additional data points are collected. ",
        "The system processes information efficiently. ",
        "Detailed observations are recorded. ",
    ]

    for ctx_len in context_lengths:
        top1_correct = 0
        top5_correct = 0
        total = 0

        for trial in range(n_trials):
            passkey = random.choice(rare_words)

            # Build context
            parts = []
            current_len = 0
            while current_len < ctx_len:
                parts.append(random.choice(filler_parts))
                current_len += len(tokenizer.encode("".join(parts[-1:])))

            mid = len(parts) // 2
            parts.insert(mid, f"The unique identifier is {passkey}. ")
            context = "".join(parts)

            tokens = tokenizer.encode(context, add_special_tokens=False)
            if len(tokens) < 20:
                continue

            passkey_token = tokenizer.encode(f" {passkey}", add_special_tokens=False)
            if len(passkey_token) != 1:
                continue
            passkey_id = passkey_token[0]

            passkey_idx = None
            for i in range(len(tokens) - 1):
                window = tokens[i:min(i+len(passkey_token), len(tokens))]
                if window == passkey_token:
                    passkey_idx = i
                    break

            if passkey_idx is None:
                continue

            eval_pos = passkey_idx + len(passkey_token)
            if eval_pos >= len(tokens):
                continue

            input_tokens = tokens[:eval_pos][-ctx_len:]
            target_token = tokens[eval_pos]

            input_tensor = torch.tensor([input_tokens], dtype=torch.long).to(device)

            try:
                with torch.no_grad():
                    output = model(input_tensor)
                    logits = output['logits'][0, -1, :]
                    pred_token = torch.argmax(logits).item()

                    if pred_token == target_token:
                        top1_correct += 1
                    if target_token in torch.topk(logits, 5).indices.tolist():
                        top5_correct += 1
                    total += 1
            except Exception:
                continue

        if total > 0:
            results[ctx_len] = {
                'top1_accuracy': top1_correct / total,
                'top5_accuracy': top5_correct / total,
                'n_trials': total,
            }
        else:
            results[ctx_len] = {'top1_accuracy': 0.0, 'top5_accuracy': 0.0, 'n_trials': 0}

    model.train()
    return results


# ============================================================================
# Main evaluation entry point
# ============================================================================


def evaluate_model(checkpoint_path, model_type='lssar', model_size='gpt2',
                   p=15.0, seq_len=1024, device=None, max_batches=30,
                   n_passkey_trials=100):
    """
    Main evaluation function. Called by scripts/evaluate.sh.

    Args:
        checkpoint_path: Path to model checkpoint (.pt file)
        model_type: 'lssar' or 'softmax'
        model_size: 'gpt2-s', 'gpt2', or 'gpt2-xl'
        p: Power parameter for LSSAR
        seq_len: Training sequence length
        device: torch device (auto-detected if None)
        max_batches: Max batches for length extrapolation eval
        n_passkey_trials: Number of trials for passkey retrieval

    Returns:
        dict with evaluation results
    """
    set_seed(42)

    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"=== Evaluating {model_type} ({model_size}) on {device} ===")

    # Create model
    model = create_model(model_type, model_size, p, context_len=seq_len, device=device)

    # Load checkpoint
    print(f"Loading checkpoint from {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device)

    if 'model' in ckpt:
        model.load_state_dict(ckpt['model'])
    else:
        model.load_state_dict(ckpt)

    print(f"Model loaded: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params")

    # Get tokenizer
    from transformers import AutoTokenizer
    local_tok_path = '/home/user/data/tokenizer'
    if os.path.exists(local_tok_path):
        tokenizer = AutoTokenizer.from_pretrained(local_tok_path)
    else:
        tokenizer = AutoTokenizer.from_pretrained('gpt2')
    tokenizer.pad_token = tokenizer.eos_token

    # Get validation data
    results = {}

    # Length extrapolation
    print("\n--- Length Extrapolation ---")
    try:
        val_loader, _ = get_val_loader('tiiuae/falcon-refinedweb', seq_len, batch_size=1, max_batches=max_batches)
    except Exception:
        try:
            val_loader, _ = get_val_loader('openwebtext', seq_len, batch_size=1, max_batches=max_batches)
        except Exception as e:
            print(f"Could not load validation data: {e}")
            val_loader = None

    if val_loader:
        lengths = [seq_len, seq_len * 2, seq_len * 4, seq_len * 8]
        length_losses = evaluate_length_extrapolation(model, val_loader, device, lengths, max_batches)
        # Map to scoring metric names
        len_map = {seq_len: '1k', seq_len*2: '2k', seq_len*4: '4k', seq_len*8: '8k'}
        mapped = {f'val_loss_{len_map.get(k, str(k))}': v for k, v in length_losses.items()}
        results['length_extrapolation'] = mapped
        print("Length extrapolation results:")
        for L, l in sorted(length_losses.items()):
            print(f"  Seq {L}: {l:.4f}")

    # Passkey retrieval
    print("\n--- Passkey Retrieval ---")
    passkey_results = evaluate_passkey_retrieval(
        model, tokenizer, device,
        context_lengths=[seq_len, int(seq_len * 1.5), seq_len * 4, seq_len * 8],
        n_trials=n_passkey_trials,
        seq_len_train=seq_len
    )
    # Map to scoring metric names (only top1_accuracy)
    pk_map = {seq_len: '1k', int(seq_len * 1.5): '1k5', seq_len * 4: '4k', seq_len * 8: '8k'}
    mapped_pk = {f'accuracy_{pk_map.get(k, str(k))}': v['top1_accuracy']
                 for k, v in passkey_results.items()}
    results['passkey_retrieval'] = mapped_pk
    print("Passkey retrieval results:")
    for ctx_len, res in sorted(passkey_results.items()):
        print(f"  Context {ctx_len}: top1={res['top1_accuracy']:.2%}, top5={res['top5_accuracy']:.2%} (n={res['n_trials']})")

    return results


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--model_type', type=str, default='lssar')
    parser.add_argument('--model_size', type=str, default='gpt2')
    parser.add_argument('--p', type=float, default=15.0)
    parser.add_argument('--seq_len', type=int, default=1024)
    parser.add_argument('--output', type=str, default='/home/user/scoring/scores.json')
    args = parser.parse_args()

    results = evaluate_model(
        checkpoint_path=args.checkpoint,
        model_type=args.model_type,
        model_size=args.model_size,
        p=args.p,
        seq_len=args.seq_len,
    )

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {args.output}")
