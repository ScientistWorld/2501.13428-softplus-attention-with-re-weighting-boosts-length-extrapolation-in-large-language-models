#!/usr/bin/env python3
"""Package a trained run as a gym submission directory.

    checkpoints/submissions/<name>/
        mixer.py      self-contained copy of method/mixer.py (defines build_mixer)
        config.json   {"mixer": <options passed to build_mixer>} + training provenance
        weights.pt    state dict of the whole model (fixed backbone + mixers)

The evaluators in eval/train and eval/test build their own fixed backbone, call
``build_mixer(n_embd, layer_idx, n_layer, config["mixer"])`` for every layer and load
weights.pt into it; nothing else in the directory is read.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
MIXER_KEYS = ("attn", "n_head", "p_init", "learn_p", "rope_base", "attn_chunk_elems")


def mixer_options(model_cfg: dict) -> dict:
    return {k: model_cfg[k] for k in MIXER_KEYS if k in model_cfg}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True, help="training output dir containing final.pt")
    ap.add_argument("--name", required=True)
    ap.add_argument("--dest_root", default="/home/user/checkpoints/submissions")
    args = ap.parse_args()

    final = torch.load(Path(args.run_dir) / "final.pt", map_location="cpu", weights_only=True)
    dest = Path(args.dest_root) / args.name
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "model.py").unlink(missing_ok=True)  # old full-model interface, no longer read
    shutil.copyfile(HERE / "mixer.py", dest / "mixer.py")
    torch.save(final["model"], dest / "weights.pt")
    info = {
        "mixer": mixer_options(final["config"]),
        "provenance": {
            "model": final["config"],
            "train_seq_len": final.get("train_seq_len"),
            "train_steps": final.get("step"),
            "train_tokens_seen": final.get("train_tokens_seen"),
            "train_args": final.get("args"),
        },
    }
    (dest / "config.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"exported {args.run_dir} -> {dest}")


if __name__ == "__main__":
    main()
