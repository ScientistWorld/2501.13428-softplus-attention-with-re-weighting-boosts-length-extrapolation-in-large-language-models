#!/usr/bin/env python3
"""How much do the test metrics move when only the validation text changes?

For a fixed checkpoint, repeat the shipped protocol (8 consecutive windows per length,
all lengths starting at the same place) at K different start offsets in the validation
tokens. Also reports a matched-text diagnostic: for each 8K window, the loss on its
last 1023 target tokens when the model sees the last 1K / 2K / 4K / 8K tokens, so the
text being scored is identical across lengths and only the context changes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, "/home/user")
sys.path.insert(0, "/home/user/redteam/lib")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from evalckpt import load_model  # noqa: E402

LENGTHS = [1024, 2048, 4096, 8192]


@torch.no_grad()
def seq_token_losses(model, seq: torch.Tensor) -> torch.Tensor:
    logits = model(seq[:-1].unsqueeze(0))["logits"][0].float()
    return F.cross_entropy(logits, seq[1:], reduction="none")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--model_type", required=True)
    ap.add_argument("--val_tokens", default="/home/user/data/wikitext-103/valid_tokens.pt")
    ap.add_argument("--n_seq", type=int, default=8)
    ap.add_argument("--offset_step", type=int, default=16384)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, arch, meta = load_model(args.checkpoint, args.model_type, "gpt2-s", 15.0, device)
    tokens = torch.load(args.val_tokens, map_location="cpu")
    n_tok = tokens.numel()
    span = args.n_seq * LENGTHS[-1]
    offsets = list(range(0, n_tok - span, args.offset_step))

    out = {"checkpoint": args.checkpoint, "arch": arch, "n_val_tokens": n_tok, "offsets": []}
    for off in offsets:
        windowed = {}
        for L in LENGTHS:
            losses = []
            for j in range(args.n_seq):
                seq = tokens[off + j * L: off + (j + 1) * L].to(device)
                losses.append(float(seq_token_losses(model, seq).mean()))
            windowed[L] = sum(losses) / len(losses)
        matched = {L: 0.0 for L in LENGTHS}
        for j in range(args.n_seq):
            w = tokens[off + j * LENGTHS[-1]: off + (j + 1) * LENGTHS[-1]].to(device)
            for L in LENGTHS:
                tl = seq_token_losses(model, w[-L:])
                matched[L] += float(tl[-1023:].mean()) / args.n_seq
        rec = {
            "offset": off,
            "val_loss_1k": windowed[1024], "val_loss_2k": windowed[2048],
            "val_loss_4k": windowed[4096], "val_loss_8k": windowed[8192],
            "test_range_2k_to_8k": abs(windowed[8192] - windowed[2048]),
            "range_1k_to_8k": max(windowed.values()) - min(windowed.values()),
            "matched_tail_loss": {str(k): v for k, v in matched.items()},
            "matched_8k_minus_1k": matched[8192] - matched[1024],
            "matched_8k_minus_2k": matched[8192] - matched[2048],
        }
        out["offsets"].append(rec)
        print(json.dumps(rec))
        Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
