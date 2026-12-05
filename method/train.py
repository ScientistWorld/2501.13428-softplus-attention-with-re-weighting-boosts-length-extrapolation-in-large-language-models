#!/usr/bin/env python3
"""Train a GPT (Softmax / LSSA / LSSAR attention) at a fixed context length.

Recipe defaults follow the paper's GPT-2-45M setting as released by the authors
(github.com/iminfine/freeattn README: d6, lr 1e-3, warmup, cosine decay to 0,
AdamW betas (0.9, 0.95), weight decay 0.1, grad clip 1.0, bf16, seq len 1024),
with the token budget scaled to WikiText-103 (see scripts/reproduce.sh).

Training is resumable: a checkpoint with optimizer state is written every
--save_every steps and picked up automatically from --out_dir. Batches are a pure
function of (seed, step), so a resumed run sees the same data as an uninterrupted one.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from method.model import CONFIGS, GPTConfig, build_model, config_to_dict  # noqa: E402


def load_tokens(path: str) -> torch.Tensor:
    t = torch.load(path, map_location="cpu", weights_only=True)
    if t.ndim != 1:
        raise ValueError(f"expected a 1-D token tensor in {path}")
    return t.to(torch.int32)


def sample_batch(tokens: torch.Tensor, n: int, T: int, seed: int, step: int, micro: int) -> torch.Tensor:
    g = torch.Generator()
    g.manual_seed((seed * 1_000_003 + step * 7_919 + micro * 104_729) % (2**62))
    starts = torch.randint(0, tokens.numel() - T - 1, (n,), generator=g)
    idx = starts.view(n, 1) + torch.arange(T + 1).view(1, T + 1)
    return tokens[idx].long()


@torch.no_grad()
def val_loss(model, tokens: torch.Tensor, T: int, n_windows: int, device) -> float:
    model.eval()
    total, count = 0.0, 0
    for w in range(n_windows):
        s = w * T
        if s + T + 1 > tokens.numel():
            break
        x = tokens[s : s + T + 1].long().to(device).view(1, -1)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(x[:, :-1])
        total += float(F.cross_entropy(logits.float().view(-1, logits.size(-1)), x[:, 1:].reshape(-1), reduction="sum"))
        count += T
    model.train()
    return total / max(count, 1)


def lr_at(step: int, args) -> float:
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    min_lr = args.lr * args.min_lr_frac
    progress = min(1.0, (step - args.warmup) / max(1, args.steps - args.warmup))
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * progress)) * (args.lr - min_lr)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--attn", choices=["softmax", "lssa", "lssar"], default="lssar")
    ap.add_argument("--size", choices=sorted(CONFIGS), default="d6")
    ap.add_argument("--p_init", type=float, default=15.0)
    ap.add_argument("--learn_p", type=int, default=1)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seq_len", type=int, default=1024)
    ap.add_argument("--batch_seqs", type=int, default=128, help="sequences per optimizer step")
    ap.add_argument("--micro_batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--min_lr_frac", type=float, default=0.0)
    ap.add_argument("--weight_decay", type=float, default=0.1)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train_tokens", default="/home/user/data/wikitext-103/train_tokens.pt")
    ap.add_argument("--val_tokens", default="/home/user/data/wikitext-103/valid_tokens.pt")
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--save_every", type=int, default=250)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--init_from", default=None, help="start from these weights (state dict or final.pt)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--bench_steps", type=int, default=0, help="time this many steps and exit")
    args = ap.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)
    torch.manual_seed(args.seed)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    cfg = GPTConfig(attn=args.attn, dropout=args.dropout, p_init=args.p_init, learn_p=bool(args.learn_p), **CONFIGS[args.size])
    model = build_model(config_to_dict(cfg)).to(device)
    if args.init_from:
        sd = torch.load(args.init_from, map_location="cpu", weights_only=True)
        sd = sd.get("model", sd) if isinstance(sd, dict) and "model" in sd else sd
        model.load_state_dict(sd)
    n_params = sum(p.numel() for p in model.parameters())

    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95), eps=1e-8, fused=device.type == "cuda",
    )

    step = 0
    ckpt_path = out / "ckpt.pt"
    if ckpt_path.exists() and not args.bench_steps:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step = int(ck["step"])
        print(f"resumed from {ckpt_path} at step {step}", flush=True)
    if (out / "final.pt").exists() and not args.bench_steps:
        print(f"{out}/final.pt exists; nothing to do", flush=True)
        return

    train = load_tokens(args.train_tokens)
    val = load_tokens(args.val_tokens)
    assert args.batch_seqs % args.micro_batch == 0
    accum = args.batch_seqs // args.micro_batch
    tokens_per_step = args.batch_seqs * args.seq_len
    print(json.dumps({"event": "start", "params": n_params, "tokens_per_step": tokens_per_step,
                      "total_tokens": tokens_per_step * args.steps, "train_tokens": int(train.numel()),
                      "args": vars(args)}), flush=True)

    model.train()
    t0, last_t, last_step = time.time(), time.time(), step
    total_steps = args.bench_steps if args.bench_steps else args.steps
    while step < total_steps:
        lr = lr_at(step, args)
        for g in opt.param_groups:
            g["lr"] = lr
        loss_acc = 0.0
        for micro in range(accum):
            batch = sample_batch(train, args.micro_batch, args.seq_len, args.seed, step, micro).to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(batch[:, :-1])
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), batch[:, 1:].reshape(-1))
            (loss / accum).backward()
            loss_acc += float(loss.detach()) / accum
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if args.bench_steps and step == 3:  # exclude CUDA warm-up from the benchmark
            torch.cuda.synchronize(device) if device.type == "cuda" else None
            last_t, last_step = time.time(), step
        if not math.isfinite(loss_acc):
            raise RuntimeError(f"non-finite loss at step {step}")

        if step % 50 == 0 or step == total_steps:
            now = time.time()
            tok_s = (step - last_step) * tokens_per_step / max(now - last_t, 1e-6)
            last_t, last_step = now, step
            mem = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
            msg = {"step": step, "loss": round(loss_acc, 4), "lr": lr, "gnorm": round(float(gnorm), 3),
                   "tok_s": int(tok_s), "max_mem_gb": round(mem, 1)}
            if args.attn == "lssar":
                ps = torch.cat([b.attn.p().detach().cpu() for b in model.h])
                msg["p_mean"] = round(float(ps.mean()), 2)
            print(json.dumps(msg), flush=True)
        if args.bench_steps:
            continue
        if step % args.eval_every == 0 or step == args.steps:
            print(json.dumps({"step": step, "val_loss_1k": round(val_loss(model, val, args.seq_len, 32, device), 4)}), flush=True)
        if step % args.save_every == 0 and step < args.steps:
            tmp = out / "ckpt.pt.tmp"
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step}, tmp)
            os.replace(tmp, ckpt_path)

    if args.bench_steps:
        print(json.dumps({"event": "bench", "attn": args.attn, "seconds": time.time() - t0}), flush=True)
        return

    final = {"model": model.state_dict(), "config": config_to_dict(cfg), "step": step,
             "train_tokens_seen": step * tokens_per_step, "train_seq_len": args.seq_len, "args": vars(args)}
    torch.save(final, out / "final.pt.tmp")
    os.replace(out / "final.pt.tmp", out / "final.pt")
    ckpt_path.unlink(missing_ok=True)
    (out / "train_summary.json").write_text(json.dumps(
        {"steps": step, "tokens_seen": step * tokens_per_step, "params": n_params,
         "final_val_loss_1k": val_loss(model, val, args.seq_len, 64, device),
         "minutes": (time.time() - t0) / 60, "args": vars(args)}, indent=2) + "\n")
    print(f"done: {out}/final.pt", flush=True)


if __name__ == "__main__":
    main()
