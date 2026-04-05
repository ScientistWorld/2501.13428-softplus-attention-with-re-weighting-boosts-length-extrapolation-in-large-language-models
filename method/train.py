#!/usr/bin/env python3
"""
Train GPT-2 with LSSAR attention on text data.
Supports both LSSAR and Softmax (baseline) models.
"""

import os
import sys
import math
import time
import json
import random
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import IterableDataset, DataLoader
import numpy as np
from tqdm import tqdm

# Add method to path
sys.path.insert(0, str(Path(__file__).parent))

from gpt_lssar import create_model, MODEL_CONFIGS


def get_tokenizer():
    """Load GPT-2 tokenizer from local path."""
    local_path = '/home/user/data/tokenizer'
    if os.path.exists(local_path):
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(local_path)
    else:
        from transformers import GPT2Tokenizer
        tok = GPT2Tokenizer.from_pretrained('gpt2')
    tok.pad_token = tok.eos_token
    return tok


class StreamingTokenizedDataset(IterableDataset):
    """Stream pre-tokenized sequences from a binary tensor file."""

    def __init__(self, tokens_path: str, seq_len: int, stride: int = None,
                 seed: int = 42, tokenizer=None):
        self.seq_len = seq_len
        self.stride = stride or seq_len
        self.seed = seed
        self.tok = tokenizer or get_tokenizer()

        tokens_file = Path(tokens_path)
        if not tokens_file.exists():
            raise FileNotFoundError(f"Token file not found: {tokens_path}")

        self.tokens = torch.load(tokens_file)
        self.total_len = len(self.tokens)
        self.pos = 0
        self.rng = random.Random(seed)

    def __iter__(self):
        self.pos = self.rng.randint(0, self.stride - 1) % self.total_len
        count = 0
        while self.pos + self.seq_len <= self.total_len and count < 10000000:
            seq = self.tokens[self.pos:self.pos + self.seq_len]
            yield seq
            self.pos += self.stride
            count += 1
            if self.pos + self.seq_len > self.total_len:
                self.pos = self.rng.randint(0, self.stride - 1) % self.total_len

    @property
    def vocab_size(self):
        return self.tok.vocab_size


def get_data_loader(seq_len: int, batch_size: int, num_workers: int = 0,
                    tokens_path: str = None, split: str = 'train', seed: int = 42):
    """Create a data loader from pre-tokenized synthetic data."""
    if tokens_path is None:
        tokens_path = f'/home/user/data/synthetic/all_tokens.pt'

    tok = get_tokenizer()
    dataset = StreamingTokenizedDataset(
        tokens_path=tokens_path,
        seq_len=seq_len,
        stride=seq_len,  # non-overlapping
        seed=seed,
        tokenizer=tok,
    )

    def collate(tokens_list):
        return torch.stack(tokens_list)

    loader = DataLoader(
        dataset, batch_size=batch_size,
        num_workers=num_workers, collate_fn=collate,
        pin_memory=True,
    )
    return loader, tok
            raise
        print(f"Warning: Could not load dataset '{dataset_name}': {e}")
        print("Falling back to synthetic text data...")
        from synthetic_data import SyntheticTextDataset
        # Need tokenizer - try local path first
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
        dataset = SyntheticTextDataset(seq_len=seq_len, tokenizer=tok, seed=42)

    def collate(tokens_list):
        # tokens_list is a list of tensors, each (seq_len,)
        # They should all be the same size
        return torch.stack(tokens_list)

    loader = DataLoader(
        dataset, batch_size=batch_size,
        num_workers=num_workers, collate_fn=collate
    )
    return loader, dataset.tok


def count_tokens_in_iterable(ds_name: str, split: str, max_samples: int = 1000) -> int:
    """Estimate tokens per sample from a small sample."""
    tok = get_tokenizer()
    tok.pad_token = tok.eos_token

    ds = load_dataset(ds_name, split=split, streaming=True, trust_remote_code=True)
    total = 0
    count = 0
    for item in ds:
        if count >= max_samples:
            break
        text = item.get('text', '')
        if text:
            total += len(tok.encode(text))
            count += 1

    if count == 0:
        return 1024  # default
    return total // count


def validate(model, val_loader, device, seq_len_eval=None):
    """Evaluate validation loss."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    n_batches = 0

    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Validating", leave=False):
            batch = batch.to(device)
            # Evaluate at different sequence lengths if specified
            if seq_len_eval and batch.shape[1] > seq_len_eval:
                # Evaluate on first seq_len_eval tokens
                batch = batch[:, :seq_len_eval]

            # Forward pass
            idx = batch[:, :-1]
            targets = batch[:, 1:]
            output = model(idx, targets)
            loss = output['loss']
            if loss is not None:
                total_loss += loss.item()
                total_tokens += 1
                n_batches += 1

    model.train()
    return total_loss / max(n_batches, 1)


def evaluate_at_lengths(model, val_data, tokenizer, device, lengths=[1024, 2048, 4096, 8192], max_batches=20):
    """Evaluate validation loss at multiple sequence lengths."""
    model.eval()
    results = {}

    for L in lengths:
        total_loss = 0.0
        count = 0

        with torch.no_grad():
            for batch in val_data:
                batch = batch.to(device)
                if batch.shape[1] < L:
                    # Pad or skip
                    if batch.shape[1] < 100:
                        continue
                    actual_len = min(L, batch.shape[1])
                    batch = batch[:, :actual_len]
                elif batch.shape[1] > L:
                    batch = batch[:, :L]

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


def main():
    parser = argparse.ArgumentParser(description="Train GPT with LSSAR or Softmax attention")
    parser.add_argument('--model_type', type=str, default='lssar', choices=['lssar', 'softmax'])
    parser.add_argument('--model_size', type=str, default='gpt2', choices=['gpt2-s', 'gpt2', 'gpt2-xl'])
    parser.add_argument('--p', type=float, default=15.0, help='Power parameter for LSSAR sharpening')
    parser.add_argument('--tokens_path', type=str, default='/home/user/data/synthetic/all_tokens.pt',
                        help='Path to pre-tokenized token file')
    parser.add_argument('--seq_len', type=int, default=1024, help='Training sequence length')
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--grad_accum', type=int, default=1)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--warmup_steps', type=int, default=100)
    parser.add_argument('--max_steps', type=int, default=2000)
    parser.add_argument('--eval_every', type=int, default=200)
    parser.add_argument('--save_every', type=int, default=500)
    parser.add_argument('--checkpoint_dir', type=str, default='/home/user/checkpoints')
    parser.add_argument('--output_dir', type=str, default='/home/user/output')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--resume', type=str, default=None, help='Resume from checkpoint')
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--text_column', type=str, default='text')
    args = parser.parse_args()

    # Setup
    device = torch.device(args.device if args.device else ('cuda' if torch.cuda.is_available() else 'cpu'))

    # Seed
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    print(f"=" * 60)
    print(f"Training: {args.model_type} | Size: {args.model_size} | p={args.p}")
    print(f"Device: {device} | Seq Len: {args.seq_len} | Batch: {args.batch_size}")
    print(f"Data: {args.tokens_path}")
    print(f"=" * 60)

    # Create output directories
    out_dir = Path(args.output_dir)
    ckpt_dir = Path(args.checkpoint_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Get model config
    config = MODEL_CONFIGS[args.model_size]

    # Create model
    print(f"Creating {args.model_type} model...")
    model = create_model(
        model_type=args.model_type,
        p=args.p,
        vocab_size=50257,
        context_len=args.seq_len,
        n_layers=config['n_layers'],
        n_heads=config['n_heads'],
        d_model=config['d_model']
    )

    # Try to load pretrained GPT-2 weights for softmax baseline (optional)
    if args.model_type == 'softmax' and args.resume is None:
        print("Attempting to load pretrained GPT-2 weights for baseline...")
        try:
            local_model = '/home/user/data/gpt2_model'
            from transformers import GPT2Model
            if os.path.exists(local_model):
                pretrained = GPT2Model.from_pretrained(local_model)
            else:
                pretrained = GPT2Model.from_pretrained('gpt2')
            # Copy weights (note: positional embeddings won't match since we use RoPE)
            with torch.no_grad():
                for (name, param), (pt_name, pt_param) in zip(model.named_parameters(), pretrained.named_parameters()):
                    if param.shape == pt_param.shape:
                        param.copy_(pt_param)
            print("Loaded pretrained weights (partial)")
            del pretrained
        except Exception as e:
            print(f"Could not load pretrained weights: {e}")

    model = model.to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)

    # Learning rate schedule (cosine decay)
    def lr_lambda(step):
        if step < args.warmup_steps:
            return step / args.warmup_steps
        progress = (step - args.warmup_steps) / max(args.max_steps - args.warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Data loaders
    tokens_path = args.tokens_path
    print(f"Loading data from {tokens_path}...")
    try:
        train_loader, tokenizer = get_data_loader(
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            tokens_path=tokens_path,
            split='train',
            seed=args.seed,
        )
        val_loader, _ = get_data_loader(
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            tokens_path=tokens_path,
            split='validation',
            seed=args.seed + 1,
        )
    except Exception as e:
        print(f"Error loading data: {e}")
        print("FATAL: Could not load data. Please generate synthetic data first.")
        sys.exit(1)

    print(f"Tokenizer: {type(tokenizer).__name__}")
    print(f"Train batches: {args.max_steps}")

    # Training loop
    model.train()
    step = 0
    total_tokens = 0
    train_start = time.time()

    pbar = tqdm(total=args.max_steps, desc=f"Train ({args.model_type})")
    val_loss_best = float('inf')

    # Training state for resuming
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler'])
        step = ckpt.get('step', 0)
        total_tokens = ckpt.get('total_tokens', 0)
        pbar.update(step)
        print(f"Resumed from step {step}")

    while step < args.max_steps:
        for batch in train_loader:
            if step >= args.max_steps:
                break

            batch = batch.to(device)

            # Forward pass
            idx = batch[:, :-1]
            targets = batch[:, 1:]
            output = model(idx, targets)
            loss = output['loss']

            if loss is None:
                continue

            # Backward pass
            loss = loss / args.grad_accum
            loss.backward()

            if (step + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            step += 1
            batch_tokens = batch.numel()
            total_tokens += batch_tokens

            # Logging
            if step % 10 == 0:
                elapsed = time.time() - train_start
                tokens_per_sec = total_tokens / elapsed if elapsed > 0 else 0
                lr = scheduler.get_last_lr()[0]
                pbar.set_postfix({
                    'loss': f'{loss.item() * args.grad_accum:.4f}',
                    'lr': f'{lr:.2e}',
                    'tok/s': f'{tokens_per_sec:.0f}'
                })

            # Evaluation
            if step % args.eval_every == 0:
                pbar.write(f"\n--- Step {step}: Evaluating ---")
                val_loss = validate(model, val_loader, device)
                pbar.write(f"  Val loss @ train_len: {val_loss:.4f}")

                # Length extrapolation evaluation
                lengths = [args.seq_len, args.seq_len * 2, args.seq_len * 4, args.seq_len * 8]
                length_losses = evaluate_at_lengths(model, val_loader, tokenizer, device, lengths, max_batches=10)
                for L, l in length_losses.items():
                    pbar.write(f"  Val loss @ {L}: {l:.4f}")

                # Save best
                if val_loss < val_loss_best:
                    val_loss_best = val_loss
                    best_path = ckpt_dir / f'{args.model_type}_best.pt'
                    torch.save({
                        'model': model.state_dict(),
                        'step': step,
                        'val_loss': val_loss,
                        'args': vars(args),
                    }, best_path)
                    pbar.write(f"  Saved best model: {best_path}")

                model.train()

            # Checkpointing
            if step % args.save_every == 0:
                ckpt_path = ckpt_dir / f'{args.model_type}_step{step}.pt'
                torch.save({
                    'model': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(),
                    'step': step,
                    'total_tokens': total_tokens,
                    'args': vars(args),
                }, ckpt_path)
                pbar.write(f"  Checkpoint: {ckpt_path}")

            pbar.update(1)

            if step >= args.max_steps:
                break

    pbar.close()

    # Final evaluation
    print("\n--- Final Evaluation ---")
    val_loss = validate(model, val_loader, device)
    print(f"Final val loss @ train_len: {val_loss:.4f}")

    lengths = [args.seq_len, args.seq_len * 2, args.seq_len * 4, args.seq_len * 8]
    length_losses = evaluate_at_lengths(model, val_loader, tokenizer, device, lengths, max_batches=30)

    print("\nLength Extrapolation Results:")
    for L, l in length_losses.items():
        print(f"  Seq {L}: {l:.4f}")

    # Save final results
    results = {
        'model_type': args.model_type,
        'model_size': args.model_size,
        'p': args.p,
        'steps': step,
        'total_tokens': total_tokens,
        'final_val_loss': val_loss,
        'length_extrapolation': {str(k): v for k, v in length_losses.items()},
        'args': vars(args),
    }

    results_path = out_dir / f'{args.model_type}_results.json'
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {results_path}")


if __name__ == '__main__':
    main()
