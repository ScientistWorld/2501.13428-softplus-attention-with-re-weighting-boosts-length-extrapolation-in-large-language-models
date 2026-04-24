#!/usr/bin/env python3
"""Download-agnostic preprocessing for WikiText-103 raw text."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("HF_HOME", "/home/user/data/downloads/hf_cache")
os.environ.setdefault("TRANSFORMERS_CACHE", os.environ["HF_HOME"])

import torch
from transformers import AutoTokenizer


def _tokenize_file(tokenizer, path: Path, chunk_lines: int = 2048) -> torch.Tensor:
    """Tokenize a raw text file incrementally to avoid loading the full split into RAM."""
    token_chunks = []
    lines = []
    total_lines = 0

    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            lines.append(line)
            total_lines += 1
            if len(lines) >= chunk_lines:
                text = "\n".join(lines)
                token_chunks.append(torch.tensor(tokenizer.encode(text, add_special_tokens=False), dtype=torch.long))
                lines.clear()

    if lines:
        text = "\n".join(lines)
        token_chunks.append(torch.tensor(tokenizer.encode(text, add_special_tokens=False), dtype=torch.long))

    if not token_chunks:
        return torch.empty(0, dtype=torch.long)

    print(f"tokenized {total_lines:,} non-empty lines from {path.name}")
    return torch.cat(token_chunks, dim=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--tokenizer_dir", type=str, default="/home/user/data/downloads/tokenizer")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir)
    tokenizer.pad_token = tokenizer.eos_token

    split_map = {
        "train": input_dir / "wiki.train.raw",
        "valid": input_dir / "wiki.valid.raw",
        "test": input_dir / "wiki.test.raw",
    }

    metadata = {"splits": {}}
    for split, path in split_map.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing raw split file: {path}")
        tokens = _tokenize_file(tokenizer, path)
        out_path = output_dir / f"{split}_tokens.pt"
        torch.save(tokens, out_path)
        metadata["splits"][split] = {
            "tokens": int(tokens.numel()),
            "path": str(out_path),
            "source": str(path),
        }
        print(f"{split}: {tokens.numel():,} tokens -> {out_path}")

    metadata["tokenizer_dir"] = args.tokenizer_dir
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
