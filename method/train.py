#!/usr/bin/env python3
"""Train GPT variants with either Softmax or LSSAR attention."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from data.text_dataset import create_dataloader
from method.gpt_lssar import MODEL_CONFIGS, create_model


def build_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    step: int,
    total_tokens: int,
    best_val: float,
    args: argparse.Namespace,
    include_optimizer_state: bool,
) -> dict:
    checkpoint = {
        "model": model.state_dict(),
        "step": step,
        "total_tokens": total_tokens,
        "best_val": best_val,
        "args": vars(args),
    }
    if include_optimizer_state:
        checkpoint["optimizer"] = optimizer.state_dict()
        checkpoint["scheduler"] = scheduler.state_dict()
    return checkpoint


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate_loss(
    model: torch.nn.Module,
    tokens_path: str,
    seq_len: int,
    batch_size: int,
    device: torch.device,
    max_batches: int,
    seed: int,
) -> float:
    loader = create_dataloader(
        tokens_path=tokens_path,
        seq_len=seq_len,
        batch_size=batch_size,
        stride=seq_len,
        seed=seed,
        max_sequences=max_batches * batch_size,
    )

    model.eval()
    total_loss = 0.0
    batches = 0
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device, non_blocking=True)
            output = model(batch[:, :-1], batch[:, 1:])
            total_loss += float(output["loss"].item())
            batches += 1
            if batches >= max_batches:
                break
    model.train()
    return total_loss / max(batches, 1)


def evaluate_lengths(
    model: torch.nn.Module,
    tokens_path: str,
    train_seq_len: int,
    batch_size: int,
    device: torch.device,
    max_batches: int,
    seed: int,
) -> dict[str, float]:
    lengths = [train_seq_len, train_seq_len * 2, train_seq_len * 4, train_seq_len * 8]
    results: dict[str, float] = {}
    for seq_len in lengths:
        batch_size_eval = 1 if seq_len > train_seq_len else batch_size
        loss = evaluate_loss(
            model=model,
            tokens_path=tokens_path,
            seq_len=seq_len,
            batch_size=batch_size_eval,
            device=device,
            max_batches=max_batches,
            seed=seed + seq_len,
        )
        results[str(seq_len)] = loss
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_type", choices=["lssar", "lssa", "softmax"], default="lssar")
    parser.add_argument("--model_size", choices=list(MODEL_CONFIGS.keys()), default="gpt2")
    parser.add_argument("--p", type=float, default=15.0)
    parser.add_argument("--train_tokens", type=str, default=None)
    parser.add_argument("--val_tokens", type=str, default=None)
    parser.add_argument(
        "--tokens_path",
        type=str,
        default=None,
        help="Backward-compatible alias that uses the same token tensor for train/val.",
    )
    parser.add_argument("--seq_len", type=int, default=1024)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--eval_batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup_steps", type=int, default=50)
    parser.add_argument("--max_steps", type=int, default=500)
    parser.add_argument("--eval_every", type=int, default=100)
    parser.add_argument(
        "--save_every",
        type=int,
        default=0,
        help="Save step checkpoints every N steps. Set to 0 to disable periodic/final step checkpoints.",
    )
    parser.add_argument("--eval_batches", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument(
        "--save_optimizer_state",
        action="store_true",
        help="Include optimizer and scheduler state in saved checkpoints for resumable runs.",
    )
    parser.add_argument(
        "--keep_last_step_checkpoints",
        type=int,
        default=1,
        help="How many periodic step checkpoints to keep on disk. Older ones are deleted after each save.",
    )
    args = parser.parse_args()

    if args.tokens_path:
        if args.train_tokens is None:
            args.train_tokens = args.tokens_path
        if args.val_tokens is None:
            args.val_tokens = args.tokens_path

    if args.train_tokens is None or args.val_tokens is None:
        parser.error("Either provide --train_tokens and --val_tokens, or provide --tokens_path.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)

    ckpt_dir = Path(args.checkpoint_dir)
    out_dir = Path(args.output_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = MODEL_CONFIGS[args.model_size]
    model = create_model(
        model_type=args.model_type,
        model_size=args.model_size,
        p=args.p,
        vocab_size=50257,
        context_len=args.seq_len,
        n_layers=cfg["n_layers"],
        n_heads=cfg["n_heads"],
        d_model=cfg["d_model"],
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=0.1,
    )

    def lr_lambda(step: int) -> float:
        if step < args.warmup_steps:
            return float(step + 1) / max(args.warmup_steps, 1)
        progress = (step - args.warmup_steps) / max(args.max_steps - args.warmup_steps, 1)
        progress = min(max(progress, 0.0), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    train_loader = create_dataloader(
        tokens_path=args.train_tokens,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        stride=args.seq_len,
        seed=args.seed,
    )

    step = 0
    total_tokens = 0
    best_val = float("inf")

    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model"])
        resumed_with_optimizer_state = False
        if "optimizer" in checkpoint and "scheduler" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
            scheduler.load_state_dict(checkpoint["scheduler"])
            resumed_with_optimizer_state = True
        step = checkpoint.get("step", 0)
        total_tokens = checkpoint.get("total_tokens", 0)
        best_val = checkpoint.get("best_val", float("inf"))
        if step > 0 and not resumed_with_optimizer_state:
            scheduler.step(step)
            print(
                f"Resumed from model-only checkpoint at step={step}; "
                "optimizer state reset but LR schedule advanced to match saved step."
            )

    print("=" * 72)
    print(
        f"Training {args.model_type} {args.model_size} on {device} | "
        f"seq_len={args.seq_len} batch={args.batch_size} steps={args.max_steps}"
    )
    print(f"Train tokens: {args.train_tokens}")
    print(f"Val tokens:   {args.val_tokens}")
    print("=" * 72)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")

    train_iter = iter(train_loader)
    start_time = time.time()
    pbar = tqdm(total=args.max_steps, initial=step, desc=f"train-{args.model_type}")

    optimizer.zero_grad(set_to_none=True)
    while step < args.max_steps:
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        batch = batch.to(device, non_blocking=True)
        output = model(batch[:, :-1], batch[:, 1:])
        loss = output["loss"] / args.grad_accum
        loss.backward()

        if (step + 1) % args.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        step += 1
        total_tokens += int(batch.numel())

        if step % 10 == 0:
            elapsed = max(time.time() - start_time, 1e-6)
            pbar.set_postfix(
                loss=f"{loss.item() * args.grad_accum:.4f}",
                lr=f"{scheduler.get_last_lr()[0]:.2e}",
                tok_s=f"{int(total_tokens / elapsed)}",
            )
        pbar.update(1)

        if step % args.eval_every == 0 or step == args.max_steps:
            val_loss = evaluate_loss(
                model=model,
                tokens_path=args.val_tokens,
                seq_len=args.seq_len,
                batch_size=args.eval_batch_size,
                device=device,
                max_batches=args.eval_batches,
                seed=args.seed + 1000,
            )
            length_results = evaluate_lengths(
                model=model,
                tokens_path=args.val_tokens,
                train_seq_len=args.seq_len,
                batch_size=args.eval_batch_size,
                device=device,
                max_batches=max(2, args.eval_batches // 2),
                seed=args.seed + 2000,
            )
            print(f"\nstep={step} val_loss={val_loss:.4f} lengths={length_results}")

            if val_loss < best_val:
                best_val = val_loss
                torch.save(
                    build_checkpoint(
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        step=step,
                        total_tokens=total_tokens,
                        best_val=best_val,
                        args=args,
                        include_optimizer_state=False,
                    ),
                    ckpt_dir / f"{args.model_type}_best.pt",
                )

        should_save_step = args.save_every > 0 and (step % args.save_every == 0 or step == args.max_steps)
        if should_save_step:
            step_path = ckpt_dir / f"{args.model_type}_step{step}.pt"
            torch.save(
                build_checkpoint(
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    step=step,
                    total_tokens=total_tokens,
                    best_val=best_val,
                    args=args,
                    include_optimizer_state=args.save_optimizer_state,
                ),
                step_path,
            )
            if args.keep_last_step_checkpoints >= 0:
                step_paths = sorted(
                    ckpt_dir.glob(f"{args.model_type}_step*.pt"),
                    key=lambda path: path.stat().st_mtime,
                    reverse=True,
                )
                for old_path in step_paths[args.keep_last_step_checkpoints :]:
                    old_path.unlink(missing_ok=True)

    pbar.close()

    final_lengths = evaluate_lengths(
        model=model,
        tokens_path=args.val_tokens,
        train_seq_len=args.seq_len,
        batch_size=args.eval_batch_size,
        device=device,
        max_batches=args.eval_batches,
        seed=args.seed + 3000,
    )
    final_train_loss = evaluate_loss(
        model=model,
        tokens_path=args.val_tokens,
        seq_len=args.seq_len,
        batch_size=args.eval_batch_size,
        device=device,
        max_batches=args.eval_batches,
        seed=args.seed + 4000,
    )

    results = {
        "model_type": args.model_type,
        "model_size": args.model_size,
        "p": args.p,
        "steps": step,
        "final_val_loss": final_train_loss,
        "length_extrapolation": final_lengths,
        "args": vars(args),
    }
    with open(out_dir / f"{args.model_type}_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
