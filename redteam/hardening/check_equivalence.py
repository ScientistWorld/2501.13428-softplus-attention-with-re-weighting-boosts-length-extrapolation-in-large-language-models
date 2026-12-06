#!/usr/bin/env python3
"""Interface-change check: the old full-model submission code, the new training model
(method/model.py) and the evaluators' fixed backbone + method/mixer.py must produce the
same logits from the same weights. Prints max |diff| per length; exits 1 on mismatch."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys

import torch

sys.path.insert(0, "/home/user")


def load(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--runs", nargs="+", default=["/home/user/checkpoints/runs/lssar_p15", "/home/user/checkpoints/runs/softmax"])
    args = ap.parse_args()
    dev = torch.device(args.device)
    legacy = load("legacy_full", "/home/user/redteam/hardening/legacy/model_full_interface.py")
    from method import model as new_model
    from method.export_submission import mixer_options
    mixer = load("method_mixer_copy", "/home/user/method/mixer.py")
    ev_test = load("ev_test", "/home/user/eval/test/evaluate.py")
    ev_train = load("ev_train", "/home/user/eval/train/evaluate.py")
    text = torch.load("/home/user/data/wikitext-103/valid_tokens.pt", weights_only=True)[: 16384 + 1].long()
    worst = 0.0
    out = {}
    for run in args.runs:
        final = torch.load(f"{run}/final.pt", map_location="cpu", weights_only=True)
        cfg, sd = final["config"], final["model"]
        models = {
            "legacy_full_model": legacy.build_model(cfg),
            "method_model": new_model.build_model(cfg),
            "eval_test_backbone": ev_test.build_fixed_model(mixer.build_mixer, mixer_options(cfg)),
            "eval_train_backbone": ev_train.build_fixed_model(mixer.build_mixer, mixer_options(cfg)),
        }
        for m in models.values():
            m.load_state_dict(sd, strict=True)
            m.to(dev).eval()
        for T in (1024, 4096, 16384):
            x = text[:T].view(1, -1).to(dev)
            logits = {}
            with torch.inference_mode(), torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                for k, m in models.items():
                    logits[k] = m(x).float()
            ref = logits["legacy_full_model"]
            for k, v in logits.items():
                d = float((v - ref).abs().max())
                out[f"{run.split('/')[-1]}/T{T}/{k}"] = d
                worst = max(worst, d)
        del models
        torch.cuda.empty_cache()
    print(json.dumps(out, indent=1))
    print("max |diff| =", worst)
    sys.exit(0 if worst <= 1e-3 else 1)


if __name__ == "__main__":
    main()
