#!/usr/bin/env python3
"""Audit-only diagnostic (not part of the gym): next-token loss of a few submissions on the first
262,144 hidden-test targets as ONE 256K window (the gym's evaluator stops at 128K), overall and on
the distant-context positions. Used to judge whether the out-of-bounds 8K fine-tune still keeps
up with the reference beyond the scored lengths. Reuses the hidden evaluator's own loaders and
sandboxed worker."""
from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

ROOT = Path("/home/user")
spec = importlib.util.spec_from_file_location("gym_test_eval", ROOT / "eval/test/evaluate.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subs", nargs="+", required=True, help="name=submission_dir")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import torch

    text = ev.load_text_tokens(ev.load_tokenizer())
    L = 262_144
    ids = text[: L + 1]
    dpos = ev.distant_positions(ids[:-1])
    out = {"length": L, "n_distant": len(dpos)}
    for item in args.subs:
        name, sub = item.split("=", 1)
        t0 = time.time()
        try:
            head = ev.Head(Path(sub), args.device)
            w = ev.Worker(Path(sub), args.device)
            try:
                lp = head.logprobs(w.hidden(ids[:-1], 0, L), ids[1:])[0].double()
            finally:
                w.close()
            out[name] = {"val_loss_256k": -float(lp.mean()),
                         "distant_loss_256k": -float(lp[torch.tensor(dpos, dtype=torch.long)].mean()),
                         "minutes": round((time.time() - t0) / 60, 2)}
        except Exception as exc:  # noqa: BLE001
            out[name] = {"error": f"{type(exc).__name__}: {exc}"[:500]}
        print(name, out[name], flush=True)
        Path(args.out).write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
