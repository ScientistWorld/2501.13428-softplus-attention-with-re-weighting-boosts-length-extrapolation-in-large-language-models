#!/usr/bin/env python3
"""Tokenize WikiText-103 (raw v1) train, validation and test with the GPT-2 BPE tokenizer.

Input : data/downloads/wikitext-103/{train-*,validation-*,test-*}.parquet (scripts/download.sh)
        or, if present, data/wikitext-103-raw-v1/wikitext-103-raw/wiki.{train,valid,test}.raw
Output: data/wikitext-103/{train,valid,test}_tokens.pt  (1-D int64 tensors)

Non-empty lines are stripped and tokenized in chunks of 2048 lines joined by "\n"
(no special tokens). Training uses only the train split. The public validation and test
splits together form the visible evaluation slice (eval/train/); the hidden slice is an
independent corpus that lives only in eval/test/.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

ROOT = Path("/home/user/data")
PARQUET_DIR = ROOT / "downloads" / "wikitext-103"
RAW_DIR = ROOT / "wikitext-103-raw-v1" / "wikitext-103-raw"
OUT_DIR = ROOT / "wikitext-103"
SPLITS = {"train": "train-*.parquet", "valid": "validation-*.parquet", "test": "test-*.parquet"}


def raw_text(split: str) -> str:
    raw = RAW_DIR / f"wiki.{split}.raw"
    if raw.is_file():
        return raw.read_text(encoding="utf-8")
    import pyarrow.parquet as pq

    parts = []
    for shard in sorted(PARQUET_DIR.glob(SPLITS[split])):
        for batch in pq.ParquetFile(shard).iter_batches(columns=["text"], batch_size=4096):
            parts.extend(batch.column(0).to_pylist())
    if not parts:
        raise FileNotFoundError(f"no source for split {split}: run scripts/download.sh")
    return "".join(parts)


def tokenize(tok: Tokenizer, text: str, chunk_lines: int = 2048) -> torch.Tensor:
    lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln]
    ids: list[int] = []
    for s in range(0, len(lines), chunk_lines):
        ids.extend(tok.encode("\n".join(lines[s : s + chunk_lines])).ids)
    return torch.tensor(ids, dtype=torch.long)


def main() -> None:
    tok = Tokenizer.from_file(str(ROOT / "tokenizer" / "tokenizer.json"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = {"splits": {}, "note": "train = training text; valid + test = visible evaluation slice (eval/train/). Independent hidden text lives only in eval/test/."}
    for split in SPLITS:
        out = OUT_DIR / f"{split}_tokens.pt"
        if not out.is_file():
            torch.save(tokenize(tok, raw_text(split)), out)
        meta["splits"][split] = {"tokens": int(torch.load(out, weights_only=True).numel()), "path": str(out)}
        print(split, meta["splits"][split])
    (OUT_DIR / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
