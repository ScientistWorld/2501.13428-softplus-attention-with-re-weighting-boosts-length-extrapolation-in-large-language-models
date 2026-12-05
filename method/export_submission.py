#!/usr/bin/env python3
"""Package a trained run as a gym submission directory.

    checkpoints/submissions/<name>/
        model.py      self-contained copy of method/model.py (defines load_model)
        config.json   model configuration + training provenance (informational)
        weights.pt    state dict

The evaluators in eval/train and eval/test only ever call
``load_model(<dir>, device)`` from model.py; nothing else in the directory is read.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True, help="training output dir containing final.pt")
    ap.add_argument("--name", required=True)
    ap.add_argument("--dest_root", default="/home/user/checkpoints/submissions")
    args = ap.parse_args()

    final = torch.load(Path(args.run_dir) / "final.pt", map_location="cpu", weights_only=True)
    dest = Path(args.dest_root) / args.name
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(HERE / "model.py", dest / "model.py")
    torch.save(final["model"], dest / "weights.pt")
    info = {
        "model": final["config"],
        "train_seq_len": final.get("train_seq_len"),
        "train_steps": final.get("step"),
        "train_tokens_seen": final.get("train_tokens_seen"),
        "train_args": final.get("args"),
    }
    (dest / "config.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"exported {args.run_dir} -> {dest}")


if __name__ == "__main__":
    main()
