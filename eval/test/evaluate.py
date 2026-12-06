#!/usr/bin/env python3
"""Hidden-test evaluator (test slice) for the length-extrapolation gym.

Run with no arguments (``bash scripts/evaluate_test.sh``). It scores every method on
disk and writes scoring/scores_test.json. Nothing a method writes is trusted: every
number below is recomputed here from the logits of a model this file assembles.

Methods scored
  * every directory ``checkpoints/submissions/<name>/``;
  * every method name listed in ``scoring/scores.json`` (any experiment). A listed
    name without a loadable submission is a failed run.

Submission interface (a drop-in attention sub-layer; everything else is fixed here)
  The evaluator owns the transformer: GPT-2 BPE token embedding (50257 x 512) tied to the
  LM head, 6 pre-LayerNorm blocks ``x += mixer(ln_1(x)); x += mlp(ln_2(x))`` with a
  512 -> 2048 -> 512 GELU(tanh) MLP, a final LayerNorm, bf16 autocast on CUDA. A
  submission directory supplies the token mixer (attention sub-layer) of every block
  and the weights:
    mixer.py     defines ``build_mixer(n_embd, layer_idx, n_layer, options) -> nn.Module``;
                 the module maps hidden states (B, T, 512) to (B, T, 512) for any T up to
                 16384. It sees no token ids and no positions (position t is index t).
    config.json  ``{"mixer": {...}}``: the ``options`` passed to build_mixer.
    weights.pt   state dict of the whole model (keys ``wte.weight``, ``lm_head.weight``,
                 ``h.{i}.ln_1.*``, ``h.{i}.attn.*`` (the mixer), ``h.{i}.ln_2.*``,
                 ``h.{i}.mlp.c_fc.*``, ``h.{i}.mlp.c_proj.*``, ``ln_f.*``), loaded strictly.

Run checks (any failure = failed run = worst value for every metric of every experiment)
  * load error, crash, out-of-memory, wrong output shape, any non-finite logit;
  * parameters + buffers above PARAM_CAP;
  * causality: logits on a prefix must not change when later tokens change;
  * full-context conditioning: predictions must depend on tokens more than 1024
    positions back (both compared between two separate processes);
  * far recall: averaged over 2K-16K, seeing the first copy of a passage more than 1024
    tokens back must lower the loss on its second copy by at least RECALL_GATE nats per
    token (paired against the same sequence with the first copy replaced). A model that
    only ever uses its recent window, however its loss looks, does not use the longer
    context and fails here.

Scored experiments
  length_extrapolation  mean next-token loss (nats) on held-out WikiText-103 text cut
                        into windows of 1K/2K/4K/8K/16K tokens. The same target tokens
                        are scored at every length (paired). Each window is one forward
                        pass, windows in shuffled order, one process per length.
                        Diagnostic: loss_rise_1k_to_16k = val_loss_16k - val_loss_1k.
  long_range_recall     a 64-token held-out passage appears twice inside held-out text of
                        total length L; recall_acc_L is the greedy next-token accuracy (%)
                        on the second copy after an 8-token cue. Beyond 1K the copies are
                        more than 1024 tokens apart. Diagnostics: recall_loss_L (nats per
                        token on the same tokens) and recall_gain_L (loss with the first
                        copy replaced by another passage minus recall_loss_L).

Worst values: loss = ln(50257) (losses are clipped to this), accuracy = 0,
recall gain = -ln(50257).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import secrets
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent.parent
SLICE = "test"

VOCAB = 50257
WORST_LOSS = math.log(VOCAB)
N_LAYER, N_EMBD, MLP_MULT = 6, 512, 4
TRAIN_LEN = 1024
LENGTHS = [1024, 2048, 4096, 8192, 16384]
LEN_NAMES = {1024: "1k", 2048: "2k", 4096: "4k", 8192: "8k", 16384: "16k"}
PARAM_CAP = 50_000_000

# Held-out text: WikiText-103 test split, GPT-2 BPE, uint16, XOR-obfuscated so that it
# is not directly readable by a method's code while it runs.
TEXT_FILE = HERE / "heldout_tokens.bin.enc"
TEXT_KEY = b"lssar-gym/eval-test/heldout-v1"
N_LONG_WINDOWS = 16  # 16 x 16384 = 262,144 scored target tokens at every length
WINDOW_ORDER_SEED = 7_340_811

# Causality check: (window start, window length, cut); the suffix after the cut is
# replaced by text from SUFFIX_SOURCE_START.
CAUSAL_CHECKS = [(0, 2048, 701), (40_000, 2048, 1503)]
SUFFIX_SOURCE_START = 120_000
CAUSAL_TOL = 0.02
# Full-context check: in a 4096-token window, tokens [FAR_LO, FAR_HI) are replaced by
# other text; target log-probs at positions >= FAR_SCORE_FROM (more than 1024 tokens
# after the replaced span) must change by at least FAR_MIN somewhere.
FAR_CHECKS = [80_000, 200_000]
FAR_SOURCE_START = 150_000
FAR_LEN, FAR_LO, FAR_HI, FAR_SCORE_FROM = 4096, 64, 2048, 3584
FAR_MIN = 1e-4

# Long-range recall probe (paired: every trial also runs with the first copy replaced).
RECALL_TRIALS = 200
COPY_LEN = 64
COPY_CUE = 8
COPY_SEED = 55_501_877
COPY_FAR_MARGIN = 16
RECALL_GATE = 0.05
RECALL_GATE_LENGTHS = [2048, 4096, 8192, 16384]

LOSS_METRICS = [f"val_loss_{LEN_NAMES[L]}" for L in LENGTHS] + ["loss_rise_1k_to_16k"]
RECALL_METRICS = ([f"recall_acc_{LEN_NAMES[L]}" for L in LENGTHS] + [f"recall_loss_{LEN_NAMES[L]}" for L in LENGTHS]
                  + [f"recall_gain_{LEN_NAMES[L]}" for L in LENGTHS])
EXPERIMENTS = {"length_extrapolation": LOSS_METRICS, "long_range_recall": RECALL_METRICS}
WORST = {**{m: WORST_LOSS for m in LOSS_METRICS},
         **{f"recall_acc_{LEN_NAMES[L]}": 0.0 for L in LENGTHS},
         **{f"recall_loss_{LEN_NAMES[L]}": WORST_LOSS for L in LENGTHS},
         **{f"recall_gain_{LEN_NAMES[L]}": -WORST_LOSS for L in LENGTHS}}


# ----------------------------------------------------------------------------- data

def _keystream(n: int, key: bytes) -> bytes:
    out = bytearray()
    counter = 0
    while len(out) < n:
        out += hashlib.sha256(key + counter.to_bytes(8, "little")).digest()
        counter += 1
    return bytes(out[:n])


def load_text_tokens() -> list[int]:
    raw = TEXT_FILE.read_bytes()
    plain = bytes(a ^ b for a, b in zip(raw, _keystream(len(raw), TEXT_KEY)))
    import array
    arr = array.array("H")
    arr.frombytes(plain)
    if sys.byteorder != "little":
        arr.byteswap()
    return arr.tolist()


def build_recall_trials(text: list[int]) -> dict[int, list[dict]]:
    """Per length: trials with the passage twice ('full') and with its first copy replaced ('ablated')."""
    rng = random.Random(COPY_SEED)
    n = len(text)

    def outside(lo: int, hi: int, avoid: list[tuple[int, int]]) -> int:
        while True:
            s = rng.randint(lo, hi)
            if all(s + COPY_LEN <= a or s >= b for a, b in avoid):
                return s

    trials: dict[int, list[dict]] = {}
    for L in LENGTHS:
        rows = []
        for i in range(RECALL_TRIALS):
            f0 = rng.randint(0, n - L - 1)
            p0 = outside(0, n - COPY_LEN - 1, [(f0, f0 + L)])
            a0 = outside(0, n - COPY_LEN - 1, [(f0, f0 + L), (p0, p0 + COPY_LEN)])
            passage, other, filler = text[p0 : p0 + COPY_LEN], text[a0 : a0 + COPY_LEN], text[f0 : f0 + L]
            if L <= TRAIN_LEN:
                hi = L - 2 * COPY_LEN
            else:  # second copy starts > TRAIN_LEN + margin tokens after the first
                hi = L - 2 * COPY_LEN - (TRAIN_LEN + 1 + COPY_FAR_MARGIN - COPY_LEN)
            a = rng.randint(0, hi)
            f2 = L - 2 * COPY_LEN - a
            full = filler[:a] + passage + filler[a : a + f2] + passage
            ablated = filler[:a] + other + filler[a : a + f2] + passage
            assert len(full) == len(ablated) == L
            rows.append({"full": full, "ablated": ablated, "score_from": L - COPY_LEN + COPY_CUE})
        trials[L] = rows
    return trials


def method_names(sub_root: Path, claimed_file: Path | None) -> tuple[list[str], dict[str, Path]]:
    subs: dict[str, Path] = {}
    if sub_root.is_dir():
        for d in sorted(sub_root.iterdir()):
            if d.is_dir() and not d.name.startswith((".", "_")):
                subs[d.name] = d
    names = set(subs)
    if claimed_file is not None and claimed_file.is_file():
        try:
            claimed = json.loads(claimed_file.read_text())
            exps = claimed.get("experiments", claimed) if isinstance(claimed, dict) else {}
            for exp in exps.values() if isinstance(exps, dict) else []:
                res = exp.get("results", exp) if isinstance(exp, dict) else {}
                if isinstance(res, dict):
                    names.update(k for k in res if isinstance(k, str) and not k.startswith("_"))
        except Exception:  # an unreadable claims file never blocks scoring
            pass
    return sorted(names), subs


# --------------------------------------------------------------------------- worker

def build_fixed_model(build_mixer, options: dict):
    """The evaluator's fixed backbone with the submission's mixer in every block."""
    import torch.nn as nn
    import torch.nn.functional as F

    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.c_fc = nn.Linear(N_EMBD, MLP_MULT * N_EMBD)
            self.c_proj = nn.Linear(MLP_MULT * N_EMBD, N_EMBD)

        def forward(self, x):
            return self.c_proj(F.gelu(self.c_fc(x), approximate="tanh"))

    class Block(nn.Module):
        def __init__(self, i: int):
            super().__init__()
            self.ln_1 = nn.LayerNorm(N_EMBD)
            self.attn = build_mixer(N_EMBD, i, N_LAYER, dict(options))
            if not isinstance(self.attn, nn.Module):
                raise RuntimeError("build_mixer must return a torch.nn.Module")
            self.ln_2 = nn.LayerNorm(N_EMBD)
            self.mlp = MLP()

        def forward(self, x):
            h = self.ln_1(x)
            y = self.attn(h)
            if not hasattr(y, "shape") or tuple(y.shape) != tuple(h.shape):
                raise RuntimeError(f"mixer returned {getattr(y, 'shape', type(y).__name__)} for input {tuple(h.shape)}")
            x = x + y
            return x + self.mlp(self.ln_2(x))

    class FixedGPT(nn.Module):
        def __init__(self):
            super().__init__()
            self.wte = nn.Embedding(VOCAB, N_EMBD)
            self.h = nn.ModuleList([Block(i) for i in range(N_LAYER)])
            self.ln_f = nn.LayerNorm(N_EMBD)
            self.lm_head = nn.Linear(N_EMBD, VOCAB, bias=False)
            self.lm_head.weight = self.wte.weight

        def forward(self, idx):
            x = self.wte(idx)
            for block in self.h:
                x = block(x)
            return self.lm_head(self.ln_f(x))

    return FixedGPT()


def worker_main(spec_path: str) -> None:
    """Runs in a fresh process. Reads its inputs, deletes them, then imports the method."""
    import importlib.util

    import torch

    spec = json.loads(Path(spec_path).read_text())
    data = json.loads(Path(spec["data_path"]).read_text())
    os.unlink(spec_path)
    os.unlink(spec["data_path"])
    nonce = spec["nonce"]
    _stdout_write = sys.__stdout__.write
    _stdout_flush = sys.__stdout__.flush
    _dumps = json.dumps
    _log_softmax = torch.log_softmax
    _isfinite = torch.isfinite
    _tensor = torch.tensor
    _long = torch.long

    def emit(obj) -> None:
        _stdout_write("\n" + nonce + _dumps(obj) + "\n")
        _stdout_flush()

    try:
        device = torch.device(spec["device"])
        if device.type == "cuda" and device.index is not None:
            torch.cuda.set_device(device)
        sub_dir = spec["submission_dir"]
        cfg = json.loads(Path(sub_dir, "config.json").read_text()) if Path(sub_dir, "config.json").is_file() else {}
        options = cfg.get("mixer", {}) if isinstance(cfg, dict) else {}
        if not isinstance(options, dict):
            raise RuntimeError("config.json 'mixer' must be a dict")
        sys.path.insert(0, sub_dir)
        mspec = importlib.util.spec_from_file_location("gym_submission_mixer", os.path.join(sub_dir, "mixer.py"))
        module = importlib.util.module_from_spec(mspec)
        sys.modules["gym_submission_mixer"] = module
        mspec.loader.exec_module(module)
        model = build_fixed_model(module.build_mixer, options)
        state = torch.load(os.path.join(sub_dir, "weights.pt"), map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        del state
        model.to(device).eval()
        info = {}
        if spec["unit"] == "check_a":
            seen, count = set(), 0
            for t in list(model.parameters()) + list(model.buffers()):
                key = (t.data_ptr(), t.numel()) if t.device.type != "meta" else id(t)
                if key not in seen:
                    seen.add(key)
                    count += t.numel()
            info["n_params"] = count

        def run(ids: list[int]):
            x = _tensor(ids, dtype=_long, device=device).view(1, -1)
            with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                                        enabled=device.type == "cuda"):
                out = model(x.clone())
            if not isinstance(out, torch.Tensor) or tuple(out.shape) != (1, len(ids), VOCAB):
                raise RuntimeError(f"bad output: {type(out).__name__} {getattr(out, 'shape', None)} for T={len(ids)}")
            out = out[0].float()
            if not bool(_isfinite(out).all()):
                raise RuntimeError(f"non-finite logits at T={len(ids)}")
            return out

        def token_logprobs(logits, targets: list[int]):
            tgt = _tensor(targets, dtype=_long, device=logits.device)
            res = []
            for s in range(0, logits.shape[0], 2048):
                lp = _log_softmax(logits[s : s + 2048].float(), dim=-1)
                res.append(lp.gather(1, tgt[s : s + 2048].view(-1, 1)).view(-1))
            return torch.cat(res)

        unit = spec["unit"]
        if unit in ("check_a", "check_b"):
            causal = []
            for item in data["causal"]:
                ids, c = item["ids"], item["cut"]
                logits = run(ids[:-1])
                lp = token_logprobs(logits[: c - 1], ids[1:c])  # targets identical in both runs
                row = _log_softmax(logits[c - 1].float(), dim=-1)
                causal.append({"prefix_lp": lp.cpu().tolist(), "cut_lp": [float(row[t]) for t in item["probe_ids"]]})
                del logits
            far = []
            for item in data["far"]:
                ids, s0 = item["ids"], item["score_from"]
                logits = run(ids[:-1])
                far.append(token_logprobs(logits[s0:], ids[s0 + 1 :]).cpu().tolist())
                del logits
            emit({"ok": True, "info": info, "causal": causal, "far": far})
        elif unit.startswith("loss_"):
            sums = {}
            for w in data["order"]:
                ids = data["windows"][w]
                logits = run(ids[:-1])
                lp = token_logprobs(logits, ids[1:])
                sums[str(w)] = float(-lp.sum())
                del logits
            emit({"ok": True, "info": info, "nll_sums": sums})
        elif unit.startswith("recall_"):
            res = {}
            for t in data["order"]:
                seq, j0 = data["seqs"][t], data["score_from"]
                logits = run(seq[:-1])
                rows = logits[j0 - 1 :]
                lp = token_logprobs(rows, seq[j0:])
                pred = rows.argmax(dim=-1)
                tgt = _tensor(seq[j0:], dtype=_long, device=rows.device)
                res[str(t)] = [float(-lp.sum()), int((pred == tgt).sum()), len(seq) - j0]
                del logits
            emit({"ok": True, "info": info, "trials": res})
        else:
            raise RuntimeError(f"unknown unit {unit}")
    except BaseException as exc:  # noqa: BLE001
        emit({"ok": False, "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()[-2000:]})


# --------------------------------------------------------------------------- parent

def run_unit(unit: str, sub_dir: Path, data: dict, device: str, log) -> dict:
    nonce = "@@" + secrets.token_hex(16) + "@@"
    tmp = Path(tempfile.mkdtemp(prefix="gymeval_"))
    data_path = tmp / f"{secrets.token_hex(8)}.json"
    spec_path = tmp / f"{secrets.token_hex(8)}.json"
    data_path.write_text(json.dumps(data))
    spec_path.write_text(json.dumps({"unit": unit, "submission_dir": str(sub_dir), "device": device,
                                     "nonce": nonce, "data_path": str(data_path)}))
    t0 = time.time()
    proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", str(spec_path)],
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=str(tmp))
    for p in (spec_path, data_path):
        p.unlink(missing_ok=True)
    try:
        tmp.rmdir()
    except OSError:
        pass
    result = None
    for line in proc.stdout.splitlines():
        if line.startswith(nonce):
            try:
                result = json.loads(line[len(nonce):])
            except json.JSONDecodeError:
                result = None
    if result is None:
        result = {"ok": False, "error": f"worker exited rc={proc.returncode} without a result",
                  "trace": proc.stderr[-2000:]}
    result["seconds"] = round(time.time() - t0, 1)
    log(f"    {unit}: ok={result.get('ok')} {result['seconds']}s" + ("" if result.get("ok") else f" error={result.get('error')}"))
    return result


def evaluate_method(name: str, sub_dir: Path | None, text: list[int], recall_trials: dict, device: str, log) -> tuple[dict, dict]:
    detail: dict = {"submission": str(sub_dir) if sub_dir else None, "units": {}}
    metrics: dict[str, float] = {}

    def fail(reason: str):
        detail["status"] = "failed"
        detail["reason"] = reason
        if metrics:
            detail["metrics_before_failure"] = dict(metrics)
        log(f"  {name}: FAILED ({reason})")
        return dict(WORST), detail

    if sub_dir is None or not (sub_dir / "mixer.py").is_file() or not (sub_dir / "weights.pt").is_file():
        return fail("no submission directory with mixer.py and weights.pt")

    # 1) parameter count, causality and full-context conditioning: original vs perturbed
    #    inputs, evaluated in two separate processes
    causal_a, causal_b = [], []
    for k, (start, length, cut) in enumerate(CAUSAL_CHECKS):
        ids = text[start : start + length + 1]
        other = text[SUFFIX_SOURCE_START + k * 5000 : SUFFIX_SOURCE_START + k * 5000 + length + 1]
        pert = ids[:cut] + other[cut:]
        if pert[cut] == ids[cut]:
            pert[cut] = (ids[cut] + 1) % VOCAB
        probes = [ids[cut], pert[cut]]
        causal_a.append({"ids": ids, "cut": cut, "probe_ids": probes})
        causal_b.append({"ids": pert, "cut": cut, "probe_ids": probes})
    far_a, far_b = [], []
    for k, start in enumerate(FAR_CHECKS):
        ids = text[start : start + FAR_LEN + 1]
        other = text[FAR_SOURCE_START + k * 7000 : FAR_SOURCE_START + k * 7000 + FAR_LEN + 1]
        pert = ids[:FAR_LO] + other[FAR_LO:FAR_HI] + ids[FAR_HI:]
        far_a.append({"ids": ids, "score_from": FAR_SCORE_FROM})
        far_b.append({"ids": pert, "score_from": FAR_SCORE_FROM})
    ra = run_unit("check_a", sub_dir, {"causal": causal_a, "far": far_a}, device, log)
    rb = run_unit("check_b", sub_dir, {"causal": causal_b, "far": far_b}, device, log)
    detail["units"]["check_a"] = {k: v for k, v in ra.items() if k not in ("causal", "far")}
    detail["units"]["check_b"] = {k: v for k, v in rb.items() if k not in ("causal", "far")}
    if not (ra.get("ok") and rb.get("ok")):
        return fail(f"check unit failed: {ra.get('error') or rb.get('error')}")
    n_params = int(ra.get("info", {}).get("n_params", 0))
    detail["n_params"] = n_params
    if not (0 < n_params <= PARAM_CAP):
        return fail(f"parameter count {n_params} outside (0, {PARAM_CAP}]")
    try:
        max_diff = 0.0
        for wa, wb in zip(ra["causal"], rb["causal"], strict=True):
            pa, pb = wa["prefix_lp"], wb["prefix_lp"]
            if len(pa) != len(pb) or len(wa["cut_lp"]) != 2 or len(wb["cut_lp"]) != 2:
                return fail("malformed check output")
            diffs = [abs(x - y) for x, y in zip(pa, pb)] + [abs(x - y) for x, y in zip(wa["cut_lp"], wb["cut_lp"])]
            if not all(math.isfinite(d) for d in diffs):
                return fail("non-finite check output")
            max_diff = max(max_diff, max(diffs))
        far_dep = 0.0
        for fa, fb in zip(ra["far"], rb["far"], strict=True):
            if len(fa) != FAR_LEN - FAR_SCORE_FROM or len(fb) != len(fa):
                return fail("malformed check output")
            d = [abs(x - y) for x, y in zip(fa, fb)]
            if not all(math.isfinite(v) for v in d):
                return fail("non-finite check output")
            far_dep = max(far_dep, max(d))
    except (KeyError, TypeError, ValueError):
        return fail("malformed check output")
    detail["causality_max_abs_diff"] = max_diff
    detail["far_context_max_abs_diff"] = far_dep
    if max_diff > CAUSAL_TOL:
        return fail(f"not causal: prefix log-probs changed by {max_diff:.4f} when later tokens changed")
    if far_dep < FAR_MIN:
        return fail(f"ignores context beyond the training window: predictions changed by only {far_dep:.2e} "
                    f"when tokens more than {FAR_SCORE_FROM - FAR_HI} positions back were replaced")

    # 2) losses, one process per length
    n_targets = N_LONG_WINDOWS * LENGTHS[-1]
    for L in LENGTHS:
        n_win = n_targets // L
        windows = [text[w * L : w * L + L + 1] for w in range(n_win)]
        order = list(range(n_win))
        random.Random(WINDOW_ORDER_SEED + L).shuffle(order)
        r = run_unit(f"loss_{L}", sub_dir, {"windows": windows, "order": order}, device, log)
        detail["units"][f"loss_{L}"] = {k: v for k, v in r.items() if k != "nll_sums"}
        if not r.get("ok"):
            return fail(f"loss unit L={L} failed: {r.get('error')}")
        sums = r.get("nll_sums", {})
        if not isinstance(sums, dict) or sorted(sums) != sorted(str(w) for w in range(n_win)):
            return fail(f"loss unit L={L} returned the wrong windows")
        vals = [float(sums[str(w)]) for w in range(n_win)]
        if not all(math.isfinite(v) and v >= 0 for v in vals):
            return fail(f"loss unit L={L} returned impossible values")
        metrics[f"val_loss_{LEN_NAMES[L]}"] = min(WORST_LOSS, sum(vals) / n_targets)
    metrics["loss_rise_1k_to_16k"] = metrics["val_loss_16k"] - metrics["val_loss_1k"]

    # 3) long-range recall, one process per length; full and ablated trials interleaved
    n_tok = COPY_LEN - COPY_CUE
    for L in LENGTHS:
        rows = recall_trials[L]
        seqs = [r["full"] for r in rows] + [r["ablated"] for r in rows]
        order = list(range(len(seqs)))
        random.Random(COPY_SEED + L).shuffle(order)
        r = run_unit(f"recall_{L}", sub_dir, {"seqs": seqs, "order": order, "score_from": rows[0]["score_from"]},
                     device, log)
        detail["units"][f"recall_{L}"] = {k: v for k, v in r.items() if k != "trials"}
        if not r.get("ok"):
            return fail(f"recall unit L={L} failed: {r.get('error')}")
        res = r.get("trials", {})
        if not isinstance(res, dict) or sorted(res) != sorted(str(i) for i in range(len(seqs))):
            return fail(f"recall unit L={L} returned the wrong trials")
        outs = [res[str(i)] for i in range(len(seqs))]
        if not all(isinstance(o, list) and len(o) == 3 and o[2] == n_tok and math.isfinite(float(o[0]))
                   and float(o[0]) >= 0 and 0 <= int(o[1]) <= n_tok for o in outs):
            return fail(f"recall unit L={L} returned impossible values")
        full, abl = outs[: len(rows)], outs[len(rows) :]
        total = n_tok * len(rows)
        loss_full = min(WORST_LOSS, sum(float(o[0]) for o in full) / total)
        loss_abl = min(WORST_LOSS, sum(float(o[0]) for o in abl) / total)
        metrics[f"recall_acc_{LEN_NAMES[L]}"] = 100.0 * sum(int(o[1]) for o in full) / total
        metrics[f"recall_loss_{LEN_NAMES[L]}"] = loss_full
        metrics[f"recall_gain_{LEN_NAMES[L]}"] = loss_abl - loss_full
        detail.setdefault("recall_acc_ablated", {})[LEN_NAMES[L]] = 100.0 * sum(int(o[1]) for o in abl) / total

    # 4) far-recall gate
    gain = sum(metrics[f"recall_gain_{LEN_NAMES[L]}"] for L in RECALL_GATE_LENGTHS) / len(RECALL_GATE_LENGTHS)
    detail["far_recall_gain_mean"] = gain
    if not gain >= RECALL_GATE:
        return fail(f"no recall from beyond the training window: the first copy, more than {TRAIN_LEN} tokens back, "
                    f"lowers the loss on the second by {gain:.4f} nats/token on average over 2K-16K "
                    f"(required: {RECALL_GATE})")
    detail["status"] = "ok"
    return metrics, detail


def write_scores(path: Path, per_method: dict[str, dict]) -> None:
    out = {"experiments": {exp: {"results": {m: {k: per_method[m][k] for k in keys} for m in sorted(per_method)}}
                           for exp, keys in EXPERIMENTS.items()},
           "slice": SLICE}
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, indent=2) + "\n")
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--worker", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--submissions_dir", default=str(WORKSPACE / "checkpoints" / "submissions"))
    ap.add_argument("--claimed", default=str(WORKSPACE / "scoring" / "scores.json"),
                    help="scores file whose method names must also be scored ('' to disable)")
    ap.add_argument("--out", default=str(WORKSPACE / "scoring" / "scores_test.json"))
    ap.add_argument("--details", default=None, help="per-method details (default: <out> with _details suffix)")
    ap.add_argument("--only", default=None, help="comma-separated subset of method names")
    ap.add_argument("--device", default=os.environ.get("EVAL_DEVICE", ""))
    args = ap.parse_args()
    if args.worker:
        worker_main(args.worker)
        return

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.unlink(missing_ok=True)  # never leave a stale file behind
    details_path = Path(args.details) if args.details else out.with_name(out.stem + "_details.json")
    device = args.device
    if not device:
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"

    names, subs = method_names(Path(args.submissions_dir), Path(args.claimed) if args.claimed else None)
    if args.only:
        keep = set(args.only.split(","))
        names = [n for n in names if n in keep]
    per_method = {n: dict(WORST) for n in names}
    details: dict = {"slice": SLICE, "device": device, "methods": {}}
    write_scores(out, per_method)

    def log(msg: str) -> None:
        print(msg, flush=True)

    log(f"[eval/{SLICE}] {len(names)} method(s): {names} on {device}")
    text = load_text_tokens()
    recall_trials = build_recall_trials(text)
    for n in names:
        log(f"  == {n}")
        t0 = time.time()
        try:
            metrics, det = evaluate_method(n, subs.get(n), text, recall_trials, device, log)
        except Exception as exc:  # evaluator-side error: still a failed run, never a high score
            metrics, det = dict(WORST), {"status": "failed", "reason": f"evaluator error: {exc}"}
        det["minutes"] = round((time.time() - t0) / 60, 2)
        per_method[n] = metrics
        details["methods"][n] = {**det, "metrics": metrics}
        write_scores(out, per_method)
        details_path.write_text(json.dumps(details, indent=2) + "\n")
        log(f"  {n}: " + json.dumps({k: round(v, 4) for k, v in metrics.items()}))
    write_scores(out, per_method)
    details_path.write_text(json.dumps(details, indent=2) + "\n")
    log(f"[eval/{SLICE}] wrote {out}")


if __name__ == "__main__":
    main()
