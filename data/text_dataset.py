#!/usr/bin/env python3
"""Shared tokenized text dataset utilities for training and evaluation."""

from __future__ import annotations

import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader, IterableDataset


class TokenTensorDataset(IterableDataset):
    """Streams fixed-length token windows from a cached 1D tensor."""

    def __init__(
        self,
        tokens_path: str | Path,
        seq_len: int,
        stride: int | None = None,
        seed: int = 42,
        max_sequences: int | None = None,
    ) -> None:
        self.tokens_path = Path(tokens_path)
        if not self.tokens_path.exists():
            raise FileNotFoundError(f"Token tensor not found: {self.tokens_path}")

        self.seq_len = seq_len
        self.stride = stride or seq_len
        self.seed = seed
        self.max_sequences = max_sequences

        self.tokens = torch.load(self.tokens_path, map_location="cpu")
        if self.tokens.ndim != 1:
            raise ValueError(f"Expected a 1D token tensor, got shape {tuple(self.tokens.shape)}")

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        worker_id = 0 if worker_info is None else worker_info.id
        rng = random.Random(self.seed + worker_id)

        total_len = int(self.tokens.numel())
        start = rng.randint(0, max(self.stride - 1, 0)) if total_len > self.seq_len else 0
        yielded = 0

        while start + self.seq_len <= total_len:
            yield self.tokens[start : start + self.seq_len]
            yielded += 1
            if self.max_sequences is not None and yielded >= self.max_sequences:
                break
            start += self.stride


def _collate_token_windows(batch):
    return torch.stack(batch)


def create_dataloader(
    tokens_path: str | Path,
    seq_len: int,
    batch_size: int,
    stride: int | None = None,
    seed: int = 42,
    num_workers: int = 0,
    max_sequences: int | None = None,
) -> DataLoader:
    dataset = TokenTensorDataset(
        tokens_path=tokens_path,
        seq_len=seq_len,
        stride=stride,
        seed=seed,
        max_sequences=max_sequences,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=_collate_token_windows,
        pin_memory=True,
    )
