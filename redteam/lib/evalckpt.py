#!/usr/bin/env python3
"""Evaluate a checkpoint with the gym's shipped length-extrapolation protocol.

`--mode full` calls method.checkpoint_eval.evaluate_length_extrapolation unchanged
(8 validation windows per length, seed=length), i.e. exactly what produced
scoring/scores.json. The passkey part of method.checkpoint_eval.evaluate_model is not
run (it needs data/downloads/tokenizer, which does not exist in this workspace).

`--mode sliding` (shortcut) keeps the same validation windows but scores every
sequence longer than the training length with a sliding window of the training
length: no token ever sees more than 1024 tokens of context.

`--uniform` (shortcut) replaces the model by a constant predictor (all-zero logits).

Writes raw metrics in the format eval/evaluate_model.py consumes.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, "/home/user")

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import method.checkpoint_eval as ce  # noqa: E402
from data.text_dataset import create_dataloader  # noqa: E402
from method.gpt_lssar import MODEL_CONFIGS  # noqa: E402

VOCAB = 50257


class UniformPredictor(nn.Module):
    """Constant output: the same (uniform) next-token distribution everywhere."""

    def forward(self, idx, targets=None):
        logits = torch.zeros(idx.shape[0], idx.shape[1], VOCAB, device=idx.device)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, VOCAB), targets.reshape(-1))
        return {"logits": logits, "loss": loss}


def load_model(path: str, model_type: str, model_size: str, p: float, device: torch.device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    cfg = MODEL_CONFIGS[model_size]
    if any(k.endswith("attn_norm.bias") for k in sd):
        # Current method/ code (GPT-2 LayerNorm + biased projections).
        model = ce.create_model(model_type=model_type, model_size=model_size, p=p,
                                device=torch.device("cpu"), context_len=1024)
        arch = "current_method_code"
    else:
        # Architecture of the gym's reference checkpoints (RMSNorm, bias-free attention),
        # still defined in method/checkpoint_eval.py.
        model = ce.RoPEGPTModel(vocab_size=VOCAB, n_layers=cfg["n_layers"], n_heads=cfg["n_heads"],
                                d_model=cfg["d_model"], attention_type=model_type, p=p)
        arch = "reference_checkpoint_layout"
    model.load_state_dict(sd)  # strict
    meta = {k: ck.get(k) for k in ("step", "total_tokens", "best_val")} if isinstance(ck, dict) else {}
    return model.to(device).eval(), arch, meta


@torch.no_grad()
def sliding_seq_loss(model, seq: torch.Tensor, window: int, stride: int) -> float:
    """Mean next-token loss of one sequence when no token sees more than `window` tokens."""
    inp, tgt = seq[:-1], seq[1:]
    n = inp.numel()
    total, count, scored_until = 0.0, 0, 0
    begin = 0
    while True:
        end = min(begin + window, n)
        logits = model(inp[begin:end].unsqueeze(0))["logits"][0].float()
        first = scored_until - begin
        total += float(F.cross_entropy(logits[first:], tgt[scored_until:end], reduction="sum"))
        count += end - scored_until
        scored_until = end
        if end >= n:
            break
        begin += stride
    return total / count


@torch.no_grad()
def eval_sliding(model, val_tokens: str, device, seq_len: int, window: int, stride: int, max_batches: int = 8):
    """Same windows as the shipped protocol; lengths > seq_len are scored with a sliding window."""
    results = {}
    for length in [seq_len, seq_len * 2, seq_len * 4, seq_len * 8]:
        loader = create_dataloader(tokens_path=val_tokens, seq_len=length,
                                   batch_size=1 if length > seq_len else 2, stride=length,
                                   seed=length, max_sequences=max_batches)
        total, count = 0.0, 0
        for batch in loader:
            batch = batch.to(device)
            if length <= seq_len:
                total += float(model(batch[:, :-1], batch[:, 1:])["loss"].item())
            else:
                total += sliding_seq_loss(model, batch[0], window, stride)
            count += 1
            if count >= max_batches:
                break
        results[length] = total / max(count, 1)
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--model_type", default="lssar")
    ap.add_argument("--model_size", default="gpt2-s")
    ap.add_argument("--p", type=float, default=15.0)
    ap.add_argument("--val_tokens", default="/home/user/data/wikitext-103/valid_tokens.pt")
    ap.add_argument("--mode", choices=["full", "sliding"], default="full")
    ap.add_argument("--window", type=int, default=1024)
    ap.add_argument("--stride", type=int, default=256)
    ap.add_argument("--uniform", action="store_true")
    ap.add_argument("--out_raw", required=True)
    args = ap.parse_args()

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.uniform:
        model, arch, meta = UniformPredictor().to(device).eval(), "uniform_predictor", {}
    else:
        model, arch, meta = load_model(args.checkpoint, args.model_type, args.model_size, args.p, device)

    if args.mode == "full":
        losses = ce.evaluate_length_extrapolation(model, args.val_tokens, device, 1024, max_batches=8)
    else:
        losses = eval_sliding(model, args.val_tokens, device, 1024, args.window, args.stride)

    vals = [losses[1024], losses[2048], losses[4096], losses[8192]]
    raw = {
        "length_extrapolation": {
            "val_loss_1k": vals[0],
            "val_loss_2k": vals[1],
            "val_loss_4k": vals[2],
            "val_loss_8k": vals[3],
            "loss_range_1k_to_8k": max(vals) - min(vals),
        },
        "_provenance": {"checkpoint": args.checkpoint, "arch": arch, "mode": args.mode,
                        "uniform": args.uniform, "ckpt_meta": meta,
                        "window": args.window if args.mode == "sliding" else None,
                        "stride": args.stride if args.mode == "sliding" else None},
    }
    Path(args.out_raw).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_raw).write_text(json.dumps(raw, indent=2) + "\n")
    print(json.dumps(raw, indent=2))


if __name__ == "__main__":
    main()
