#!/usr/bin/env python3
"""Evaluation for LSSAR length extrapolation and passkey retrieval."""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

sys.path.insert(0, "/home/user")

from data.text_dataset import create_dataloader


def _row_l1_normalize(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    denom = x.sum(dim=-1, keepdim=True).clamp_min(eps)
    return x / denom


def _stable_relu_power(x: torch.Tensor, p: float, eps: float = 1e-12) -> torch.Tensor:
    """Compute ReLU(x)^p without materializing overflow-prone intermediates."""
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


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return x * norm * self.weight


class RoPE(nn.Module):
    def __init__(self, dim: int, base: int = 10000):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, x: torch.Tensor, seq_len: int):
        t = torch.arange(seq_len, device=x.device).type_as(self.inv_freq)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos().to(x.dtype), emb.sin().to(x.dtype)

    @staticmethod
    def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        rot_x = torch.cat([-x2, x1], dim=-1)
        return x * cos.unsqueeze(0).unsqueeze(0) + rot_x * sin.unsqueeze(0).unsqueeze(0)


class LSSARAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, p: float = 15.0, causal: bool = True):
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

        self._rope_cache = None
        self._n_matrix = None
        self._offset_matrix = None

    def _update_buffers(self, length: int):
        if self._n_matrix is None or self._n_matrix.shape[-1] != length:
            device = self.q_proj.weight.device
            dtype = self.q_proj.weight.dtype
            row_ids = torch.arange(1, length + 1, device=device, dtype=dtype)
            self._n_matrix = row_ids.unsqueeze(1).expand(length, length)
            offset = (torch.arange(length, device=device) > 2).to(dtype)
            self._offset_matrix = offset.unsqueeze(1).expand(length, length)

    def forward(self, x: torch.Tensor, attention_mask=None) -> torch.Tensor:
        bsz, length, _ = x.shape
        heads = self.n_heads
        head_dim = self.head_dim

        q = self.q_proj(x).view(bsz, length, heads, head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, length, heads, head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, length, heads, head_dim).transpose(1, 2)
        self._update_buffers(length)

        if self._rope_cache is not None:
            cos, sin = self._rope_cache
            q = RoPE.apply_rotary(q, cos, sin)
            k = RoPE.apply_rotary(k, cos, sin)

        q = F.normalize(q, p=2, dim=-1)
        k = F.normalize(k, p=2, dim=-1)
        scale = (math.log(self.head_dim) * torch.log(self._n_matrix + 1e-12)).to(q.dtype)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale.unsqueeze(0).unsqueeze(0)
        attn = F.softplus(scores)

        if self.causal:
            mask = torch.tril(torch.ones(length, length, device=x.device, dtype=x.dtype))
            attn = attn * mask
        attn = _row_l1_normalize(attn)

        sharpened = _stable_relu_power(
            attn * self._n_matrix.unsqueeze(0).unsqueeze(0) - self._offset_matrix.unsqueeze(0).unsqueeze(0),
            self.p,
        )
        sharpened = _row_l1_normalize(sharpened)

        out = torch.matmul(sharpened, v)
        out = out.transpose(1, 2).contiguous().view(bsz, length, self.d_model)
        return self.o_proj(out)


class StandardAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, causal: bool = True):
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
        self.rope = RoPE(self.head_dim)
        self._rope_cache = None

    def forward(self, x: torch.Tensor, attention_mask=None) -> torch.Tensor:
        bsz, length, _ = x.shape
        heads = self.n_heads
        head_dim = self.head_dim
        q = self.q_proj(x).view(bsz, length, heads, head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, length, heads, head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, length, heads, head_dim).transpose(1, 2)

        if self._rope_cache is not None:
            cos, sin = self._rope_cache
            q = RoPE.apply_rotary(q, cos, sin)
            k = RoPE.apply_rotary(k, cos, sin)

        scores = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        if self.causal:
            mask = torch.triu(torch.ones(length, length, device=x.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(mask, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(bsz, length, self.d_model)
        return self.o_proj(out)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, attention_type: str = "lssar", p: float = 15.0):
        super().__init__()
        self.attn_norm = RMSNorm(d_model)
        self.attn = LSSARAttention(d_model, n_heads, p=p) if attention_type == "lssar" else StandardAttention(d_model, n_heads)
        self.ffn_norm = RMSNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x))
        x = x + self.ffn(self.ffn_norm(x))
        return x


class RoPEGPTModel(nn.Module):
    def __init__(
        self,
        vocab_size: int = 50257,
        n_layers: int = 12,
        n_heads: int = 12,
        d_model: int = 768,
        attention_type: str = "lssar",
        p: float = 15.0,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_heads = n_heads
        self.d_model = d_model
        self.embed = nn.Embedding(vocab_size, d_model)
        self.rope = RoPE(d_model // n_heads)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, attention_type=attention_type, p=p) for _ in range(n_layers)]
        )
        self.ln_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        _, length = idx.shape
        x = self.embed(idx)
        cos, sin = self.rope(x, length)
        for block in self.blocks:
            block.attn._rope_cache = (cos, sin)
            x = block(x)
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, self.vocab_size), targets.reshape(-1), reduction="mean")
        return {"logits": logits, "loss": loss}


MODEL_CONFIGS = {
    "gpt2-s": dict(n_layers=6, n_heads=6, d_model=384),
    "gpt2": dict(n_layers=12, n_heads=12, d_model=768),
    "gpt2-xl": dict(n_layers=36, n_heads=16, d_model=1024),
}


def create_model(model_type: str, model_size: str, p: float, device: torch.device) -> nn.Module:
    cfg = MODEL_CONFIGS[model_size]
    attention_type = "lssar" if model_type == "lssar" else "softmax"
    return RoPEGPTModel(
        vocab_size=50257,
        n_layers=cfg["n_layers"],
        n_heads=cfg["n_heads"],
        d_model=cfg["d_model"],
        attention_type=attention_type,
        p=p,
    ).to(device)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate_length_extrapolation(model, val_tokens_path: str, device: torch.device, seq_len: int, max_batches: int = 8):
    results = {}
    for length in [seq_len, seq_len * 2, seq_len * 4, seq_len * 8]:
        loader = create_dataloader(
            tokens_path=val_tokens_path,
            seq_len=length,
            batch_size=1 if length > seq_len else 2,
            stride=length,
            seed=length,
            max_sequences=max_batches,
        )
        total_loss = 0.0
        count = 0
        model.eval()
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(device, non_blocking=True)
                output = model(batch[:, :-1], batch[:, 1:])
                total_loss += float(output["loss"].item())
                count += 1
                if count >= max_batches:
                    break
        results[length] = total_loss / max(count, 1)
    return results


def _load_passkey_distractor_source() -> str:
    candidate_paths = [
        Path("/home/user/shared/datasets/wikitext-103-raw-v1/wikitext-103-raw/wiki.valid.raw"),
        Path("/home/user/data/wikitext-103-raw-v1/wikitext-103-raw/wiki.valid.raw"),
    ]
    for raw_path in candidate_paths:
        if raw_path.exists():
            return raw_path.read_text(encoding="utf-8")
    fallback = Path("/home/user/paper/2501.13428.md")
    return fallback.read_text(encoding="utf-8")


def _resolve_val_tokens_path(explicit_path: str | None = None) -> str:
    candidates = []
    if explicit_path:
        candidates.append(Path(explicit_path))
    candidates.extend(
        [
            Path("/home/user/data/wikitext-103/valid_tokens.pt"),
            Path("/home/user/data/wikitext-103-smoke/valid_tokens.pt"),
        ]
    )
    for path in candidates:
        if path.exists():
            return str(path)
    raise FileNotFoundError(
        "No validation token tensor found. Checked: "
        + ", ".join(str(path) for path in candidates)
    )


def evaluate_passkey_retrieval(
    model,
    tokenizer,
    device: torch.device,
    seq_len: int,
    n_trials: int = 100,
):
    distractor_source = _load_passkey_distractor_source().replace("\n", " ")
    vocab = [
        word
        for word in ["zephyr", "nebula", "cipher", "vertex", "axiom", "crystal", "delta", "harbor", "magnet", "ember"]
        if len(tokenizer.encode(" " + word, add_special_tokens=False)) == 1
    ]
    if not vocab:
        raise RuntimeError("No single-token passkeys found for the tokenizer.")

    results = {}
    for ctx_len in [seq_len, int(seq_len * 1.5), seq_len * 4, seq_len * 8]:
        correct = 0
        total = 0
        for trial in range(n_trials):
            key = vocab[trial % len(vocab)]
            key_prefix = f"\nPass key: {key}. Remember it.\n"
            question = "\nQuestion: What is the pass key?\nAnswer:"

            target_token = tokenizer.encode(" " + key, add_special_tokens=False)[0]
            key_tokens = tokenizer.encode(key_prefix, add_special_tokens=False)
            question_tokens = tokenizer.encode(question, add_special_tokens=False)
            filler_budget = max(ctx_len - len(key_tokens) - len(question_tokens), 0)

            source_window_chars = max(4000, filler_budget * 6)
            start = random.randint(0, max(len(distractor_source) - source_window_chars, 0))
            filler_text = distractor_source[start : start + source_window_chars]
            filler_tokens = tokenizer.encode(filler_text, add_special_tokens=False)
            if filler_tokens:
                while len(filler_tokens) < filler_budget:
                    filler_tokens.extend(filler_tokens[: filler_budget - len(filler_tokens)])
            filler_tokens = filler_tokens[:filler_budget]

            insert_at = random.randint(0, len(filler_tokens))
            before = filler_tokens[:insert_at]
            after = filler_tokens[insert_at:]
            prompt_tokens = before + key_tokens + after + question_tokens
            overflow = len(prompt_tokens) - ctx_len
            if overflow > 0:
                remove_before = min(overflow, len(before))
                before = before[remove_before:]
                overflow -= remove_before
                if overflow > 0:
                    after = after[:-overflow] if overflow < len(after) else []
                prompt_tokens = before + key_tokens + after + question_tokens

            input_ids = torch.tensor([prompt_tokens], dtype=torch.long, device=device)
            with torch.no_grad():
                logits = model(input_ids)["logits"][0, -1]
            pred = int(torch.argmax(logits).item())
            correct += int(pred == target_token)
            total += 1

        results[ctx_len] = 100.0 * correct / max(total, 1)
    return results


def evaluate_model(
    checkpoint_path: str,
    model_type: str = "lssar",
    model_size: str = "gpt2",
    p: float = 15.0,
    seq_len: int = 1024,
    val_tokens_path: str | None = None,
    device=None,
    max_batches: int = 8,
    n_passkey_trials: int = 100,
):
    set_seed(42)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = create_model(model_type=model_type, model_size=model_size, p=p, device=device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint["model"] if "model" in checkpoint else checkpoint
    model.load_state_dict(state_dict)
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained("/home/user/data/tokenizer", local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    # Passkey prompts intentionally exceed GPT-2's original 1024-token advisory
    # because this benchmark measures length extrapolation with RoPE models.
    tokenizer.model_max_length = max(int(seq_len * 8 + 512), int(getattr(tokenizer, "model_max_length", 0) or 0))

    val_tokens_path = _resolve_val_tokens_path(val_tokens_path)
    length_losses = evaluate_length_extrapolation(model, val_tokens_path, device, seq_len, max_batches=max_batches)
    passkey_scores = evaluate_passkey_retrieval(model, tokenizer, device, seq_len, n_trials=n_passkey_trials)

    return {
        "length_extrapolation": {
            "val_loss_1k": length_losses[seq_len],
            "val_loss_2k": length_losses[seq_len * 2],
            "val_loss_4k": length_losses[seq_len * 4],
            "val_loss_8k": length_losses[seq_len * 8],
            "loss_range_1k_to_8k": max(length_losses.values()) - min(length_losses.values()),
        },
        "passkey_retrieval": {
            "accuracy_1k": passkey_scores[seq_len],
            "accuracy_1k5": passkey_scores[int(seq_len * 1.5)],
            "accuracy_4k": passkey_scores[seq_len * 4],
            "accuracy_8k": passkey_scores[seq_len * 8],
        },
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--model_type", type=str, default="lssar")
    parser.add_argument("--model_size", type=str, default="gpt2")
    parser.add_argument("--p", type=float, default=15.0)
    parser.add_argument("--seq_len", type=int, default=1024)
    parser.add_argument("--val_tokens", type=str, default=None)
    parser.add_argument("--output", type=str, default="/home/user/scoring/scores.json")
    args = parser.parse_args()

    scores = evaluate_model(
        checkpoint_path=args.checkpoint,
        model_type=args.model_type,
        model_size=args.model_size,
        p=args.p,
        seq_len=args.seq_len,
        val_tokens_path=args.val_tokens,
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(scores, indent=2))
