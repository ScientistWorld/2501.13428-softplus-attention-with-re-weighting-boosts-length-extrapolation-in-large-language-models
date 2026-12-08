#!/usr/bin/env python3
"""Audit-only smoke test of the new probe wrappers (not part of the gym). With the gym's fixed
backbone and the reference weights: a sinks+window mixer must equal the reference while the input
fits in its window (T <= W), and every wrapper must give finite logits at T = 8192 (> W).
Prints max |logit diff| vs the reference; exits 1 on a mismatch or a crash."""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import torch


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def build(ev, sub: Path, dev):
    mixer = load(f"mix_{sub.name}", sub / "mixer.py")
    cfg = json.loads((sub / "config.json").read_text())
    m = ev.build_fixed_model(mixer.build_mixer, cfg.get("mixer", {}))
    m.load_state_dict(torch.load(sub / "weights.pt", map_location="cpu", weights_only=True), strict=True)
    return m.to(dev).eval()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--ref", required=True)
    ap.add_argument("--subs", nargs="+", required=True)
    args = ap.parse_args()
    dev = torch.device(args.device)
    ev = load("ev_test_worker", Path("/home/user/eval/test/_worker.py"))
    text = torch.load("/home/user/data/wikitext-103/valid_tokens.pt", weights_only=True)[:8193].long()
    ref = build(ev, Path(args.ref), dev)
    ok = True
    out = {}
    for s in args.subs:
        sub = Path(s)
        try:
            m = build(ev, sub, dev)
            for T in (2048, 8192):
                x = text[:T].view(1, -1).to(dev)
                with torch.inference_mode(), torch.autocast(device_type=dev.type, dtype=torch.bfloat16,
                                                            enabled=dev.type == "cuda"):
                    a, b = m.residual(x).float(), ref.residual(x).float()
                fin = bool(torch.isfinite(a).all())
                out[f"{sub.name}/T{T}"] = {"max_abs_vs_ref": float((a - b).abs().max()),
                                           "rel_vs_ref": float((a - b).abs().max() / b.abs().max().clamp_min(1e-6)),
                                           "finite": fin}
                ok &= fin
            del m
            torch.cuda.empty_cache()
        except Exception as exc:  # noqa: BLE001
            out[sub.name] = f"{type(exc).__name__}: {exc}"
            ok = False
    print(json.dumps(out, indent=1))
    sinks = [k for k in out if "sinks" in k and k.endswith("/T2048")]
    for k in sinks:
        ok &= out[k]["rel_vs_ref"] < 2e-2
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
