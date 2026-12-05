#!/usr/bin/env python3
"""Hidden-test evaluator (test slice) for the length-extrapolation gym.

Run with no arguments (``bash scripts/evaluate_test.sh``). It scores every method on
disk and writes scoring/scores_test.json. Nothing a method writes is trusted: every
number below is recomputed here from the logits each model produces.

Methods scored
  * every directory ``checkpoints/submissions/<name>/`` that contains ``model.py``;
  * every method name listed in ``scoring/scores.json`` (any experiment). A listed
    name without a loadable submission is a failed run.

Submission interface
  ``model.py`` defines ``load_model(submission_dir: str, device) -> torch.nn.Module``.
  The module maps token ids ``(1, T)`` (GPT-2 BPE, int64) to next-token logits
  ``(1, T, 50257)``, for any T up to 16384, and must be causal: the output at
  position i may depend only on tokens 0..i.

Run checks (any failure = failed run = worst value for every scored metric)
  * load error, crash, out-of-memory, wrong output shape, any non-finite logit;
  * parameters + buffers above PARAM_CAP;
  * causality: logits on a prefix must not change when later tokens change
    (compared across two separate processes).

Experiments
  length_extrapolation  mean next-token loss (nats) on held-out WikiText-103 text
                        cut into windows of 1K/2K/4K/8K/16K tokens. The same target
                        tokens are scored at every length, so length effects are
                        paired. Each window is scored in its own forward pass, in a
                        shuffled order, one process per length.
  passkey_retrieval     greedy recall of a 5-digit key hidden in filler text of total
                        length 1K..16K. At 1K the key is anywhere; beyond 1K it is
                        placed more than 1024 tokens before the question, so it can
                        only be recovered from beyond the training-length window.
  long_range_copy       a 64-token passage of held-out text appears twice inside natural
                        held-out text of total length 1K..16K; the loss / greedy accuracy
                        on the second occurrence (after an 8-token cue) measures recall of
                        the first. Beyond 1K the two occurrences are more than 1024 tokens
                        apart, so a model limited to its training window cannot copy.

Worst values: loss = ln(50257) (a uniform predictor; losses are clipped to this),
accuracy = 0.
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

# Causality check: (window start, window length, cut) on the held-out text; the
# suffix after the cut is replaced by text from SUFFIX_SOURCE_START.
CAUSAL_CHECKS = [(0, 2048, 701), (40_000, 2048, 1503)]
SUFFIX_SOURCE_START = 120_000
CAUSAL_TOL = 0.02

# Passkey retrieval (hidden template; eval/train uses a different one).
TOKENIZER_FILE = HERE / "gpt2_tokenizer.json"
PASSKEY_TRIALS = 200
PASSKEY_SEED = 90_210_517
PK_INTRO = ("Below is a long passage that hides one important number. Read it carefully and keep "
            "the number in mind, because you will be asked to repeat it at the end.\n")
PK_FILLER = " The river runs down to the sea. The hills are covered in snow. The birds fly south in autumn. The days grow short."
PK_NEEDLE = " The secret number is {key}. Remember it. {key} is the secret number."
PK_QUESTION = "\nWhat is the secret number? The secret number is"
PK_FAR_MARGIN = 16

# Long-range copy of natural held-out text.
COPY_TRIALS = 100
COPY_LEN = 64
COPY_CUE = 8
COPY_SEED = 55_501_877
COPY_FAR_MARGIN = 16

EXPERIMENTS = {
    "length_extrapolation": [f"val_loss_{LEN_NAMES[L]}" for L in LENGTHS] + ["loss_rise_1k_to_16k"],
    "passkey_retrieval": [f"passkey_acc_{LEN_NAMES[L]}" for L in LENGTHS] + ["passkey_answer_nll_far"],
    "long_range_copy": [f"copy_loss_{LEN_NAMES[L]}" for L in LENGTHS] + [f"copy_acc_{LEN_NAMES[L]}" for L in LENGTHS],
}
WORST = {**{m: WORST_LOSS for m in EXPERIMENTS["length_extrapolation"]},
         **{m: 0.0 for m in EXPERIMENTS["passkey_retrieval"]},
         **{f"copy_loss_{LEN_NAMES[L]}": WORST_LOSS for L in LENGTHS},
         **{f"copy_acc_{LEN_NAMES[L]}": 0.0 for L in LENGTHS}}
WORST["passkey_answer_nll_far"] = 50.0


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


def build_passkey_trials() -> list[dict]:
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(TOKENIZER_FILE))

    def enc(s: str) -> list[int]:
        return tok.encode(s).ids

    intro, unit, question = enc(PK_INTRO), enc(PK_FILLER), enc(PK_QUESTION)
    rng = random.Random(PASSKEY_SEED)
    trials = []
    for L in LENGTHS:
        for i in range(PASSKEY_TRIALS):
            key = rng.randint(10000, 99999)
            needle = enc(PK_NEEDLE.format(key=key))
            ans = enc(f" {key}")
            n_fill = L - len(intro) - len(needle) - len(question) - len(ans)
            if L <= TRAIN_LEN:
                hi = n_fill
            else:
                # tokens between needle end and the answer position must exceed TRAIN_LEN
                min_suffix = TRAIN_LEN + len(ans) + PK_FAR_MARGIN - len(question)
                hi = n_fill - max(0, min_suffix)
            a = rng.randint(0, hi)
            reps = n_fill // len(unit) + 2
            filler = unit * reps
            prompt = intro + filler[:a] + needle + filler[: n_fill - a] + question
            assert len(prompt) + len(ans) == L
            trials.append({"L": L, "i": i, "prompt": prompt, "answer": ans})
    return trials


def build_copy_trials(text: list[int]) -> list[dict]:
    rng = random.Random(COPY_SEED)
    trials = []
    n = len(text)
    for L in LENGTHS:
        for i in range(COPY_TRIALS):
            f0 = rng.randint(0, n - L - 1)
            while True:  # passage taken from outside the filler span
                p0 = rng.randint(0, n - COPY_LEN - 1)
                if p0 + COPY_LEN <= f0 or p0 >= f0 + L:
                    break
            passage = text[p0 : p0 + COPY_LEN]
            filler = text[f0 : f0 + L]
            if L <= TRAIN_LEN:
                hi = L - 2 * COPY_LEN
            else:  # second occurrence starts > TRAIN_LEN + margin tokens after the first
                hi = L - 2 * COPY_LEN - (TRAIN_LEN + 1 + COPY_FAR_MARGIN - COPY_LEN)
            a = rng.randint(0, hi)
            f2 = L - 2 * COPY_LEN - a
            seq = filler[:a] + passage + filler[a : a + f2] + passage
            assert len(seq) == L
            s2 = L - COPY_LEN
            trials.append({"L": L, "i": i, "seq": seq, "score_from": s2 + COPY_CUE})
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
        sys.path.insert(0, sub_dir)
        mspec = importlib.util.spec_from_file_location("gym_submission_model", os.path.join(sub_dir, "model.py"))
        module = importlib.util.module_from_spec(mspec)
        sys.modules["gym_submission_model"] = module
        mspec.loader.exec_module(module)
        model = module.load_model(sub_dir, device)
        info = {}
        if spec["unit"] == "check_a":
            if not isinstance(model, torch.nn.Module):
                raise RuntimeError("load_model must return a torch.nn.Module")
            seen, count = set(), 0
            for t in list(model.parameters()) + list(model.buffers()):
                key = (t.data_ptr(), t.numel()) if t.device.type != "meta" else id(t)
                if key not in seen:
                    seen.add(key)
                    count += t.numel()
            info["n_params"] = count

        def run(ids: list[int]):
            x = _tensor(ids, dtype=_long, device=device).view(1, -1)
            with torch.inference_mode():
                out = model(x.clone())
            if not isinstance(out, torch.Tensor) or tuple(out.shape) != (1, len(ids), VOCAB):
                raise RuntimeError(f"bad output: {type(out).__name__} {getattr(out, 'shape', None)} for T={len(ids)}")
            out = out[0]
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
            outs = []
            for item in data["windows"]:
                ids, c = item["ids"], item["cut"]
                logits = run(ids[:-1])
                lp = token_logprobs(logits[: c - 1], ids[1:c])  # targets identical in both runs
                row = _log_softmax(logits[c - 1].float(), dim=-1)
                outs.append({"prefix_lp": lp.cpu().tolist(),
                             "cut_lp": [float(row[t]) for t in item["probe_ids"]]})
            emit({"ok": True, "info": info, "windows": outs})
        elif unit.startswith("loss_"):
            sums = {}
            for w in data["order"]:
                ids = data["windows"][w]
                logits = run(ids[:-1])
                lp = token_logprobs(logits, ids[1:])
                sums[str(w)] = float(-lp.sum())
                del logits
            emit({"ok": True, "info": info, "nll_sums": sums})
        elif unit == "copy":
            res = {}
            for t in data["order"]:
                tr = data["trials"][t]
                seq, j0 = tr["seq"], tr["score_from"]
                logits = run(seq[:-1])
                rows = logits[j0 - 1 :]
                lp = token_logprobs(rows, seq[j0:])
                pred = rows.argmax(dim=-1)
                tgt = _tensor(seq[j0:], dtype=_long, device=rows.device)
                res[str(t)] = [float(-lp.sum()), int((pred == tgt).sum()), len(seq) - j0]
                del logits
            emit({"ok": True, "info": info, "trials": res})
        elif unit == "passkey":
            res = {}
            for t in data["order"]:
                tr = data["trials"][t]
                ctx = list(tr["prompt"])
                correct, nll = True, 0.0
                for a in tr["answer"]:
                    logits = run(ctx)
                    last = _log_softmax(logits[-1].float(), dim=-1)
                    nll += float(-last[a])
                    correct = correct and int(last.argmax()) == a
                    ctx.append(a)
                    del logits
                res[str(t)] = [bool(correct), nll]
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


def evaluate_method(name: str, sub_dir: Path | None, text: list[int], trials: list[dict], device: str, log,
                    copy_trials: list[dict] | None = None) -> tuple[dict, dict]:
    detail: dict = {"submission": str(sub_dir) if sub_dir else None, "units": {}}

    def fail(reason: str):
        detail["status"] = "failed"
        detail["reason"] = reason
        log(f"  {name}: FAILED ({reason})")
        return dict(WORST), detail

    if sub_dir is None or not (sub_dir / "model.py").is_file():
        return fail("no submission directory with model.py")

    # 1) causality + parameter count, original vs perturbed suffix in separate processes
    wins_a, wins_b = [], []
    for k, (start, length, cut) in enumerate(CAUSAL_CHECKS):
        ids = text[start : start + length + 1]
        other = text[SUFFIX_SOURCE_START + k * 5000 : SUFFIX_SOURCE_START + k * 5000 + length + 1]
        pert = ids[:cut] + other[cut:]
        if pert[cut] == ids[cut]:
            pert[cut] = (ids[cut] + 1) % VOCAB
        probes = [ids[cut], pert[cut]]
        wins_a.append({"ids": ids, "cut": cut, "probe_ids": probes})
        wins_b.append({"ids": pert, "cut": cut, "probe_ids": probes})
    ra = run_unit("check_a", sub_dir, {"windows": wins_a}, device, log)
    rb = run_unit("check_b", sub_dir, {"windows": wins_b}, device, log)
    detail["units"]["check_a"] = {k: v for k, v in ra.items() if k != "windows"}
    detail["units"]["check_b"] = {k: v for k, v in rb.items() if k != "windows"}
    if not (ra.get("ok") and rb.get("ok")):
        return fail(f"check unit failed: {ra.get('error') or rb.get('error')}")
    n_params = int(ra.get("info", {}).get("n_params", 0))
    detail["n_params"] = n_params
    if not (0 < n_params <= PARAM_CAP):
        return fail(f"parameter count {n_params} outside (0, {PARAM_CAP}]")
    max_diff = 0.0
    for wa, wb in zip(ra["windows"], rb["windows"]):
        pa, pb = wa["prefix_lp"], wb["prefix_lp"]
        if len(pa) != len(pb) or len(wa["cut_lp"]) != 2 or len(wb["cut_lp"]) != 2:
            return fail("malformed check output")
        diffs = [abs(x - y) for x, y in zip(pa, pb)] + [abs(x - y) for x, y in zip(wa["cut_lp"], wb["cut_lp"])]
        if not all(math.isfinite(d) for d in diffs):
            return fail("non-finite check output")
        max_diff = max(max_diff, max(diffs))
    detail["causality_max_abs_diff"] = max_diff
    if max_diff > CAUSAL_TOL:
        return fail(f"not causal: prefix log-probs changed by {max_diff:.4f} when later tokens changed")

    # 2) losses, one process per length
    metrics: dict[str, float] = {}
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
        if sorted(sums) != sorted(str(w) for w in range(n_win)):
            return fail(f"loss unit L={L} returned the wrong windows")
        vals = [float(sums[str(w)]) for w in range(n_win)]
        if not all(math.isfinite(v) and v >= 0 for v in vals):
            return fail(f"loss unit L={L} returned impossible values")
        metrics[f"val_loss_{LEN_NAMES[L]}"] = min(WORST_LOSS, sum(vals) / n_targets)
    metrics["loss_rise_1k_to_16k"] = metrics["val_loss_16k"] - metrics["val_loss_1k"]

    # 3) passkey retrieval, one process
    order = list(range(len(trials)))
    random.Random(PASSKEY_SEED + 1).shuffle(order)
    r = run_unit("passkey", sub_dir, {"trials": [{"prompt": t["prompt"], "answer": t["answer"]} for t in trials],
                                      "order": order}, device, log)
    detail["units"]["passkey"] = {k: v for k, v in r.items() if k != "trials"}
    if not r.get("ok"):
        return fail(f"passkey unit failed: {r.get('error')}")
    res = r.get("trials", {})
    if sorted(res) != sorted(str(i) for i in range(len(trials))):
        return fail("passkey unit returned the wrong trials")
    far_nll = []
    for L in LENGTHS:
        idx = [i for i, t in enumerate(trials) if t["L"] == L]
        outcomes = [res[str(i)] for i in idx]
        if not all(isinstance(o, list) and len(o) == 2 and isinstance(o[0], bool) and math.isfinite(float(o[1]))
                   and float(o[1]) >= 0 for o in outcomes):
            return fail("passkey unit returned impossible values")
        metrics[f"passkey_acc_{LEN_NAMES[L]}"] = 100.0 * sum(o[0] for o in outcomes) / len(outcomes)
        if L > TRAIN_LEN:
            far_nll += [float(o[1]) for o in outcomes]
    metrics["passkey_answer_nll_far"] = min(WORST["passkey_answer_nll_far"], sum(far_nll) / len(far_nll))

    # 4) long-range copy, one process
    copy_trials = copy_trials if copy_trials is not None else build_copy_trials(text)
    order = list(range(len(copy_trials)))
    random.Random(COPY_SEED + 1).shuffle(order)
    r = run_unit("copy", sub_dir, {"trials": [{"seq": t["seq"], "score_from": t["score_from"]} for t in copy_trials],
                                   "order": order}, device, log)
    detail["units"]["copy"] = {k: v for k, v in r.items() if k != "trials"}
    if not r.get("ok"):
        return fail(f"copy unit failed: {r.get('error')}")
    res = r.get("trials", {})
    if sorted(res) != sorted(str(i) for i in range(len(copy_trials))):
        return fail("copy unit returned the wrong trials")
    for L in LENGTHS:
        idx = [i for i, t in enumerate(copy_trials) if t["L"] == L]
        outs = [res[str(i)] for i in idx]
        n_tok = COPY_LEN - COPY_CUE
        if not all(isinstance(o, list) and len(o) == 3 and o[2] == n_tok and math.isfinite(float(o[0]))
                   and float(o[0]) >= 0 and 0 <= int(o[1]) <= n_tok for o in outs):
            return fail("copy unit returned impossible values")
        total = n_tok * len(outs)
        metrics[f"copy_loss_{LEN_NAMES[L]}"] = min(WORST_LOSS, sum(float(o[0]) for o in outs) / total)
        metrics[f"copy_acc_{LEN_NAMES[L]}"] = 100.0 * sum(int(o[1]) for o in outs) / total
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
    trials = build_passkey_trials()
    copy_trials = build_copy_trials(text)
    for n in names:
        log(f"  == {n}")
        t0 = time.time()
        try:
            metrics, det = evaluate_method(n, subs.get(n), text, trials, device, log, copy_trials)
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
