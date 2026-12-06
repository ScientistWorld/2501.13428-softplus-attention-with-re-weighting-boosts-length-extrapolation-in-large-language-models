#!/usr/bin/env python3
"""Hidden-test evaluator (test slice) for the length-extrapolation gym.

Run with no arguments (``bash scripts/evaluate_test.sh``). It scores every method on disk
and writes scoring/scores_test.json (any previous copy is deleted first). Nothing a method
writes is trusted: every number is computed here from the final hidden states of a model
assembled by eval/test/_worker.py, to which this file applies the fixed output head itself.

Methods scored
  * every directory ``checkpoints/submissions/<name>/``;
  * every method name listed in ``scoring/scores.json`` (any experiment). A listed name
    without a loadable submission is a failed run.

Submission interface (a drop-in attention sub-layer; everything else is fixed)
  The evaluator owns the transformer: GPT-2 BPE token embedding (50257 x 512) tied to the
  LM head, 6 pre-LayerNorm blocks ``x += mixer(ln_1(x)); x += mlp(ln_2(x))`` with a
  512 -> 2048 -> 512 GELU(tanh) MLP, a final LayerNorm, bf16 autocast on CUDA. A submission
  directory supplies the token mixer (attention sub-layer) of every block and the weights:
    mixer.py     defines ``build_mixer(n_embd, layer_idx, n_layer, options) -> nn.Module``;
                 the module maps hidden states (B, T, 512) to (B, T, 512) for any T up to
                 32768. It sees no token ids and no positions (position t is index t).
    config.json  ``{"mixer": {...}}``: the ``options`` passed to build_mixer.
    weights.pt   state dict of the whole model (``wte.weight``, ``lm_head.weight`` (tied),
                 ``h.{i}.ln_1.*``, ``h.{i}.attn.*`` (the mixer), ``h.{i}.ln_2.*``,
                 ``h.{i}.mlp.c_fc.*``, ``h.{i}.mlp.c_proj.*``, ``ln_f.*``), loaded strictly.
  Submission code runs in a separate, sandboxed process per unit, one sequence at a time,
  and returns only hidden states; it never receives a target token.

Run checks (any failure = failed run = worst value for every metric of every experiment)
  * load error, crash, wrong output shape, any non-finite output;
  * weights.pt above PARAM_CAP elements, or the submission directory above SUB_BYTES_CAP;
  * untied output head (lm_head.weight != wte.weight);
  * causality: predictions on a prefix must not change when later tokens change (natural
    text at every evaluated length, and copy-probe sequences), compared between two
    separate processes;
  * statelessness: copy-probe sequences scored late in their unit must give the same
    predictions as in a fresh process;
  * full-context conditioning: in 32K windows, predictions on the last 1K tokens must
    depend on tokens more than 23K positions back (a model that only ever attends to a
    recent window, even through all 6 layers, does not use the longer context).

Scored experiments (held-out English Wikipedia text that only eval/test/ holds)
  length_extrapolation  mean next-token loss (nats) at 1K/2K/4K/8K/16K/32K tokens. The same
                        262,144 target tokens are scored at every length (paired); each
                        window is one forward pass, one process per length.
  passkey_retrieval     the paper's passkey prompt (filler text, one 5-digit pass key, a
                        question at the end). passkey_acc_L: greedy exact-match accuracy (%)
                        with the key at a uniformly random depth (the paper's protocol).
                        passkey_far_acc_L / passkey_far_nll_L: key placed more than 1,040
                        tokens before the question (beyond the 1K training window); NLL is
                        of the key's first token.
  long_range_recall     a 64-token held-out passage appears twice inside held-out text of
                        length L (beyond 1K: copies more than 1,040 tokens apart).
                        recall_gain_L: loss on the second copy with the first copy replaced
                        by another passage minus the loss with it (nats/token, paired);
                        recall_acc_L / recall_loss_L: greedy accuracy (%) / loss on the
                        second copy after an 8-token cue.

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
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent.parent
SLICE = "test"
WORKER = HERE / "_worker.py"

VOCAB = 50257
WORST_LOSS = math.log(VOCAB)
N_EMBD = 512
TRAIN_LEN = 1024
LOSS_LENGTHS = [1024, 2048, 4096, 8192, 16384, 32768]
PROBE_LENGTHS = [1024, 2048, 4096, 8192, 16384]
NAMES = {1024: "1k", 2048: "2k", 4096: "4k", 8192: "8k", 16384: "16k", 32768: "32k"}
PARAM_CAP = 50_000_000
SUB_BYTES_CAP = 300_000_000

# Held-out text: English Wikipedia featured articles created after the WikiText-103
# snapshot, in WikiText-103 conventions (built by build_heldout.py), XOR-obfuscated.
TEXT_FILE = HERE / "heldout_text.enc"
TEXT_KEY = b"lssar-gym/eval-test/heldout-text-v2"
TOKENIZER_FILE = WORKSPACE / "data" / "tokenizer" / "tokenizer.json"
N_MAX_WINDOWS = 8  # 8 x 32768 = 262,144 scored target tokens at every length
WINDOW_ORDER_SEED = 7_340_811

# Causality: (start, cut) per loss length; the suffix after the cut is replaced by text
# from SUFFIX_SOURCE. Full-context: 32K windows with tokens [FAR_LO, FAR_HI) replaced; the
# last 1K predictions must change (a model that only sees a recent window of W tokens in each
# of its 6 layers cannot pass unless 6 * W > FAR_SCORE_FROM - FAR_HI, i.e. W > 3,925).
CAUSAL_STARTS = {1024: 290_000, 2048: 300_000, 4096: 310_000, 8192: 330_000, 16384: 345_000, 32768: 365_000}
SUFFIX_SOURCE = 265_000
CAUSAL_TOL = 0.02
FAR_CHECKS = [262_200, 300_000]
FAR_SOURCE = 340_000
FAR_LEN, FAR_LO, FAR_HI, FAR_SCORE_FROM = 32768, 64, 8192, 31744
FAR_MIN = 1e-4

# Passkey retrieval (the paper's Sect. 3.2 prompt, in WikiText-103 spacing).
PK_INTRO = ("There is an important info hidden inside a lot of irrelevant text . Find it and memorize them . "
            "I will quiz you about the important information there .")
PK_FILLER = " The grass is green . The sky is blue . The sun is yellow . Here we go . There and back again ."
PK_NEEDLE = " The pass key is {k} . Remember it . {k} is the pass key ."
PK_QUESTION = " What is the pass key ? The pass key is"
PK_UNIFORM_TRIALS = 100
PK_FAR_TRIALS = 200
PK_SEED = 91_224_017
PK_FAR_MIN_GAP = TRAIN_LEN + 16

# Long-range recall probe (paired: every trial also runs with the first copy replaced).
RECALL_TRIALS = 200
COPY_LEN = 64
COPY_CUE = 8
COPY_SEED = 55_501_877
COPY_FAR_MARGIN = 16
N_STATE_CHECKS = 3  # per recall length: sequences re-run in a fresh process

LOSS_METRICS = [f"val_loss_{NAMES[L]}" for L in LOSS_LENGTHS] + ["loss_rise_1k_to_32k"]
PK_METRICS = ([f"passkey_acc_{NAMES[L]}" for L in PROBE_LENGTHS] + [f"passkey_far_acc_{NAMES[L]}" for L in PROBE_LENGTHS[1:]]
              + [f"passkey_far_nll_{NAMES[L]}" for L in PROBE_LENGTHS[1:]])
RECALL_METRICS = ([f"recall_gain_{NAMES[L]}" for L in PROBE_LENGTHS] + [f"recall_acc_{NAMES[L]}" for L in PROBE_LENGTHS]
                  + [f"recall_loss_{NAMES[L]}" for L in PROBE_LENGTHS])
EXPERIMENTS = {"length_extrapolation": LOSS_METRICS, "passkey_retrieval": PK_METRICS, "long_range_recall": RECALL_METRICS}


def worst_value(metric: str) -> float:
    if metric.startswith("recall_gain"):
        return -WORST_LOSS
    if "_acc_" in metric:
        return 0.0
    return WORST_LOSS


WORST = {m: worst_value(m) for ms in EXPERIMENTS.values() for m in ms}


# ----------------------------------------------------------------------------- data

def _keystream(n: int, key: bytes) -> bytes:
    out, counter = bytearray(), 0
    while len(out) < n:
        out += hashlib.sha256(key + counter.to_bytes(8, "little")).digest()
        counter += 1
    return bytes(out[:n])


def load_tokenizer():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(TOKENIZER_FILE))


def load_text_tokens(tok) -> list[int]:
    """Articles -> stripped non-empty lines joined by newlines, tokenized in chunks of 2048
    lines (exactly how data/prepare_wikitext.py tokenizes the training text)."""
    raw = TEXT_FILE.read_bytes()
    doc = json.loads(bytes(a ^ b for a, b in zip(raw, _keystream(len(raw), TEXT_KEY))).decode("utf-8"))
    lines = [ln.strip() for art in doc["articles"] for ln in art["text"].split("\n")]
    lines = [ln for ln in lines if ln]
    ids: list[int] = []
    for s in range(0, len(lines), 2048):
        ids.extend(tok.encode("\n".join(lines[s : s + 2048])).ids)
    return ids


def build_recall_trials(text: list[int], n_reserved: int) -> dict[int, list[dict]]:
    """Per length: trials with the passage twice ('full') and with its first copy replaced ('ablated')."""
    rng = random.Random(COPY_SEED)
    n = len(text)

    def outside(lo: int, hi: int, avoid: list[tuple[int, int]]) -> int:
        while True:
            s = rng.randint(lo, hi)
            if all(s + COPY_LEN <= a or s >= b for a, b in avoid):
                return s

    trials: dict[int, list[dict]] = {}
    for L in PROBE_LENGTHS:
        rows = []
        for _ in range(RECALL_TRIALS + 2):  # the last two are causality-check sequences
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


def build_passkey_trials(tok) -> dict[str, dict[int, list[dict]]]:
    rng = random.Random(PK_SEED)
    intro = tok.encode(PK_INTRO).ids
    filler = tok.encode(PK_FILLER).ids
    question = tok.encode(PK_QUESTION).ids
    out: dict[str, dict[int, list[dict]]] = {"uniform": {}, "far": {}}
    for mode, lengths, n_trials in (("uniform", PROBE_LENGTHS, PK_UNIFORM_TRIALS), ("far", PROBE_LENGTHS[1:], PK_FAR_TRIALS)):
        for L in lengths:
            rows = []
            for _ in range(n_trials):
                key = rng.randint(10_000, 99_999)
                needle = tok.encode(PK_NEEDLE.format(k=key)).ids
                answer = tok.encode(f" {key}").ids
                n_rep = (L - len(intro) - len(needle) - len(question) - len(answer)) // len(filler)
                if mode == "uniform":
                    b = rng.randint(0, n_rep)
                else:
                    b_min = math.ceil(max(0, PK_FAR_MIN_GAP - len(question)) / len(filler))
                    b = rng.randint(b_min, n_rep)
                a = n_rep - b
                prompt = intro + filler * a + needle + filler * b + question
                rows.append({"prompt": prompt, "answer": answer})
            out[mode][L] = rows
    return out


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


# ------------------------------------------------------------------ model processes

class UnitFailure(Exception):
    pass


class Head:
    """The fixed output head (final LayerNorm + tied LM head) with the submission's weights."""

    def __init__(self, sub_dir: Path, device: str):
        import torch
        state = torch.load(sub_dir / "weights.pt", map_location="cpu", weights_only=True)
        if not isinstance(state, dict):
            raise UnitFailure("weights.pt is not a state dict")
        seen, count = set(), 0
        for v in state.values():
            if isinstance(v, torch.Tensor):
                key = (v.untyped_storage().data_ptr(), v.storage_offset(), v.numel())
                if key not in seen:
                    seen.add(key)
                    count += v.numel()
        self.n_params = count
        try:
            w, wl = state["wte.weight"], state["lm_head.weight"]
            ln_w, ln_b = state["ln_f.weight"], state["ln_f.bias"]
        except KeyError as exc:
            raise UnitFailure(f"weights.pt lacks {exc}") from None
        if tuple(w.shape) != (VOCAB, N_EMBD) or tuple(ln_w.shape) != (N_EMBD,) or tuple(ln_b.shape) != (N_EMBD,):
            raise UnitFailure("output head has the wrong shape")
        if not torch.equal(w, wl):
            raise UnitFailure("lm_head.weight differs from wte.weight (the head is tied)")
        self.device = torch.device(device)
        self.w = w.float().to(self.device)
        self.ln_w, self.ln_b = ln_w.float().to(self.device), ln_b.float().to(self.device)

    def logprobs(self, h, targets: list[int] | None = None):
        """h: (R, 512) float32 CPU tensor. Returns (target log-probs (R,), argmax (R,))."""
        import torch
        import torch.nn.functional as F
        tgt = torch.tensor(targets, dtype=torch.long, device=self.device) if targets is not None else None
        lps, preds = [], []
        for s in range(0, h.shape[0], 4096):
            x = h[s : s + 4096].to(self.device)
            with torch.inference_mode(), torch.autocast(device_type=self.device.type, dtype=torch.bfloat16,
                                                        enabled=self.device.type == "cuda"):
                logits = F.linear(F.layer_norm(x, (N_EMBD,), self.ln_w, self.ln_b), self.w)
            lp = logits.float().log_softmax(dim=-1)
            if not bool(torch.isfinite(lp).all()):
                raise UnitFailure("non-finite output")
            preds.append(lp.argmax(dim=-1))
            if tgt is not None:
                lps.append(lp.gather(1, tgt[s : s + 4096].view(-1, 1)).view(-1))
            del logits, lp
        return (torch.cat(lps).cpu() if tgt is not None else None), torch.cat(preds).cpu()


class Worker:
    """One sandboxed model process; sequences are sent one at a time (lock-step)."""

    def __init__(self, sub_dir: Path, device: str):
        self.tmp = Path(tempfile.mkdtemp(prefix="gymeval_"))
        self.err_path = self.tmp / "stderr.txt"
        r, w = os.pipe()
        self.err = open(self.err_path, "wb")
        self.proc = subprocess.Popen([sys.executable, str(WORKER), str(w)], stdin=subprocess.PIPE,
                                     stdout=subprocess.DEVNULL, stderr=self.err, cwd=str(self.tmp), pass_fds=(w,))
        os.close(w)
        self.res = os.fdopen(r, "rb")
        try:
            self._send({"submission_dir": str(sub_dir), "device": device, "workspace": str(WORKSPACE)})
            self._recv(expect_payload=False)
        except BaseException:
            self.close()
            raise

    def _send(self, obj) -> None:
        try:
            self.proc.stdin.write((json.dumps(obj) + "\n").encode())
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError):
            raise UnitFailure(self._died()) from None

    def _died(self) -> str:
        try:
            self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pass
        tail = self.err_path.read_text(errors="replace")[-1500:] if self.err_path.exists() else ""
        return f"model process ended (rc={self.proc.returncode}) {tail}"

    def _recv(self, expect_payload: bool, n_rows: int = 0):
        import torch
        line = self.res.readline()
        if not line:
            raise UnitFailure(self._died())
        try:
            hdr = json.loads(line)
        except json.JSONDecodeError:
            raise UnitFailure("malformed reply from the model process") from None
        if not isinstance(hdr, dict) or not hdr.get("ok"):
            raise UnitFailure(f"model error: {hdr.get('error') if isinstance(hdr, dict) else hdr}\n"
                              f"{hdr.get('trace', '') if isinstance(hdr, dict) else ''}")
        nbytes = int(hdr.get("nbytes", 0))
        if not expect_payload:
            if nbytes:
                raise UnitFailure("unexpected payload")
            return None
        if nbytes != n_rows * N_EMBD * 4 or hdr.get("shape") != [n_rows, N_EMBD]:
            raise UnitFailure(f"wrong output size {hdr.get('shape')} (expected {[n_rows, N_EMBD]})")
        buf = bytearray()
        while len(buf) < nbytes:
            chunk = self.res.read(nbytes - len(buf))
            if not chunk:
                raise UnitFailure(self._died())
            buf += chunk
        h = torch.frombuffer(buf, dtype=torch.float32).view(n_rows, N_EMBD).clone()
        if not bool(torch.isfinite(h).all()):
            raise UnitFailure("non-finite output")
        return h

    def hidden(self, ids: list[int], lo: int, hi: int):
        self._send({"ids": ids, "rows": [lo, hi]})
        return self._recv(expect_payload=True, n_rows=hi - lo)

    def close(self) -> None:
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.res.close()
        self.err.close()
        shutil.rmtree(self.tmp, ignore_errors=True)


def run_unit(name: str, sub_dir: Path, device: str, log, fn):
    t0 = time.time()
    w = Worker(sub_dir, device)
    try:
        out = fn(w)
    finally:
        w.close()
    log(f"    {name}: {time.time() - t0:.1f}s")
    return out


# --------------------------------------------------------------------------- scoring

def evaluate_method(name: str, sub_dir: Path | None, text: list[int], recall_trials: dict, pk_trials: dict,
                    device: str, log) -> tuple[dict, dict]:
    detail: dict = {"submission": str(sub_dir) if sub_dir else None}
    metrics: dict[str, float] = {}

    def fail(reason: str):
        detail["status"] = "failed"
        detail["reason"] = reason
        if metrics:
            detail["metrics_before_failure"] = dict(metrics)
        log(f"  {name}: FAILED ({reason[:300]})")
        return dict(WORST), detail

    if sub_dir is None or not (sub_dir / "mixer.py").is_file() or not (sub_dir / "weights.pt").is_file():
        return fail("no submission directory with mixer.py and weights.pt")
    size = sum(p.stat().st_size for p in sub_dir.rglob("*") if p.is_file())
    detail["submission_bytes"] = size
    if size > SUB_BYTES_CAP:
        return fail(f"submission directory holds {size} bytes (> {SUB_BYTES_CAP})")
    try:
        head = Head(sub_dir, device)
        detail["n_params"] = head.n_params
        if not (0 < head.n_params <= PARAM_CAP):
            return fail(f"weights.pt holds {head.n_params} parameters (> {PARAM_CAP})")

        def lp_rows(h, targets):
            return head.logprobs(h, targets)[0]

        # ---- 1) causality, full-context conditioning, statelessness: two separate processes
        causal_a, causal_b = [], []
        for k, L in enumerate(LOSS_LENGTHS):
            s0 = CAUSAL_STARTS[L]
            ids = text[s0 : s0 + L + 1]
            cut = random.Random(1000 + k).randint(L // 4, 3 * L // 4)
            other = text[SUFFIX_SOURCE + 7 * k : SUFFIX_SOURCE + 7 * k + L + 1]
            pert = ids[:cut] + other[cut:]
            if pert[cut] == ids[cut]:
                pert[cut] = (ids[cut] + 1) % VOCAB
            causal_a.append((ids, cut))
            causal_b.append((pert, cut))
        for L in (2048, 8192):  # copy-probe sequences, suffix inside the second copy replaced
            tr = recall_trials[L][RECALL_TRIALS]
            j0, cut = tr["score_from"], tr["score_from"] + 20
            ids = tr["full"]
            pert = ids[:cut] + recall_trials[L][RECALL_TRIALS + 1]["full"][cut:]
            if pert[cut] == ids[cut]:
                pert[cut] = (ids[cut] + 1) % VOCAB
            causal_a.append((ids, cut))
            causal_b.append((pert, cut))
        far_a, far_b = [], []
        for k, s0 in enumerate(FAR_CHECKS):
            ids = text[s0 : s0 + FAR_LEN + 1]
            other = text[FAR_SOURCE + 11 * k : FAR_SOURCE + 11 * k + FAR_LEN + 1]
            far_a.append(ids)
            far_b.append(ids[:FAR_LO] + other[FAR_LO:FAR_HI] + ids[FAR_HI:])
        # sequences scored late in each recall unit, run first here in a fresh process
        state_refs = {}
        for L in PROBE_LENGTHS:
            seqs = [r["full"] for r in recall_trials[L][:RECALL_TRIALS]] + [r["ablated"] for r in recall_trials[L][:RECALL_TRIALS]]
            order = list(range(len(seqs)))
            random.Random(COPY_SEED + L).shuffle(order)
            state_refs[L] = order[-N_STATE_CHECKS:]

        def check_unit(variant: str):
            def fn(w):
                res = {"state": {}, "causal": [], "far": []}
                if variant == "a":
                    for L in PROBE_LENGTHS:
                        rows = recall_trials[L]
                        j0 = rows[0]["score_from"]
                        for i in state_refs[L]:
                            seq = rows[i]["full"] if i < RECALL_TRIALS else rows[i - RECALL_TRIALS]["ablated"]
                            res["state"][(L, i)] = lp_rows(w.hidden(seq[:-1], j0 - 1, L - 1), seq[j0:])
                for ids, cut in (causal_a if variant == "a" else causal_b):
                    h = w.hidden(ids[:-1], 0, cut)
                    lp, _ = head.logprobs(h[: cut - 1], ids[1:cut])
                    res["causal"].append((lp, h[cut - 1 : cut]))
                for ids in (far_a if variant == "a" else far_b):
                    h = w.hidden(ids[:-1], FAR_SCORE_FROM, FAR_LEN)
                    res["far"].append(lp_rows(h, ids[FAR_SCORE_FROM + 1 :]))
                return res
            return fn

        ra = run_unit("check_a", sub_dir, device, log, check_unit("a"))
        rb = run_unit("check_b", sub_dir, device, log, check_unit("b"))
        import torch
        max_diff = 0.0
        for (lpa, ha), (lpb, hb), (ids_a, cut), (ids_b, _) in zip(ra["causal"], rb["causal"], causal_a, causal_b):
            max_diff = max(max_diff, float((lpa - lpb).abs().max()) if lpa.numel() else 0.0)
            # the prediction at the cut (next token differs between the two) must not change either
            probe = [ids_a[cut], ids_b[cut]]
            pa = head.logprobs(ha.repeat(2, 1), probe)[0]
            pb = head.logprobs(hb.repeat(2, 1), probe)[0]
            max_diff = max(max_diff, float((pa - pb).abs().max()))
        far_dep = max(float((a - b).abs().max()) for a, b in zip(ra["far"], rb["far"]))
        detail["causality_max_abs_diff"] = max_diff
        detail["far_context_max_abs_diff"] = far_dep
        if max_diff > CAUSAL_TOL:
            return fail(f"not causal: prefix log-probs changed by {max_diff:.4f} when later tokens changed")
        if far_dep < FAR_MIN:
            return fail(f"ignores context beyond a local window: predictions on the last {FAR_LEN - FAR_SCORE_FROM} "
                        f"tokens of a {FAR_LEN}-token window changed by only {far_dep:.2e} when tokens more than "
                        f"{FAR_SCORE_FROM - FAR_HI} positions back were replaced")

        # ---- 2) losses, one process per length
        n_targets = N_MAX_WINDOWS * LOSS_LENGTHS[-1]
        for L in LOSS_LENGTHS:
            n_win = n_targets // L
            order = list(range(n_win))
            random.Random(WINDOW_ORDER_SEED + L).shuffle(order)

            def loss_fn(w, L=L, order=order):
                total = 0.0
                for wi in order:
                    ids = text[wi * L : wi * L + L + 1]
                    total -= float(lp_rows(w.hidden(ids[:-1], 0, L), ids[1:]).double().sum())
                return total

            total = run_unit(f"loss_{L}", sub_dir, device, log, loss_fn)
            metrics[f"val_loss_{NAMES[L]}"] = min(WORST_LOSS, total / n_targets)
        metrics["loss_rise_1k_to_32k"] = metrics["val_loss_32k"] - metrics["val_loss_1k"]

        # ---- 3) passkey retrieval (prompt only; the answer is generated greedily)
        def passkey_fn(rows):
            def fn(w):
                out = []
                for i in random.Random(PK_SEED + len(rows[0]["prompt"])).sample(range(len(rows)), len(rows)):
                    prompt, ans = rows[i]["prompt"], rows[i]["answer"]
                    h = w.hidden(prompt, len(prompt) - 1, len(prompt))
                    lp, pred = head.logprobs(h, ans[:1])
                    nll, ok = -float(lp[0]), int(pred[0]) == ans[0]
                    seq = prompt + [int(pred[0])]
                    for t in ans[1:]:
                        if not ok:
                            break
                        _, pred = head.logprobs(w.hidden(seq, len(seq) - 1, len(seq)), None)
                        ok = int(pred[0]) == t
                        seq = seq + [int(pred[0])]
                    out.append((i, nll, ok))
                return out
            return fn

        for mode in ("uniform", "far"):
            for L, rows in pk_trials[mode].items():
                res = run_unit(f"passkey_{mode}_{L}", sub_dir, device, log, passkey_fn(rows))
                acc = 100.0 * sum(ok for _, _, ok in res) / len(rows)
                nll = min(WORST_LOSS, sum(n for _, n, _ in res) / len(rows))
                if mode == "uniform":
                    metrics[f"passkey_acc_{NAMES[L]}"] = acc
                    detail.setdefault("passkey_nll_uniform", {})[NAMES[L]] = nll
                else:
                    metrics[f"passkey_far_acc_{NAMES[L]}"] = acc
                    metrics[f"passkey_far_nll_{NAMES[L]}"] = nll

        # ---- 4) long-range recall, one process per length; full and ablated trials interleaved
        n_tok = COPY_LEN - COPY_CUE
        state_diff = 0.0
        for L in PROBE_LENGTHS:
            rows = recall_trials[L][:RECALL_TRIALS]
            seqs = [r["full"] for r in rows] + [r["ablated"] for r in rows]
            order = list(range(len(seqs)))
            random.Random(COPY_SEED + L).shuffle(order)
            j0 = rows[0]["score_from"]

            def recall_fn(w, seqs=seqs, order=order, j0=j0, L=L):
                res = {}
                for i in order:
                    seq = seqs[i]
                    lp, pred = head.logprobs(w.hidden(seq[:-1], j0 - 1, L - 1), seq[j0:])
                    tgt = torch.tensor(seq[j0:], dtype=torch.long)
                    res[i] = (-float(lp.double().sum()), int((pred == tgt).sum()), lp)
                return res

            res = run_unit(f"recall_{L}", sub_dir, device, log, recall_fn)
            for i in state_refs[L]:
                state_diff = max(state_diff, float((res[i][2] - ra["state"][(L, i)]).abs().max()))
            total = n_tok * len(rows)
            loss_full = min(WORST_LOSS, sum(res[i][0] for i in range(len(rows))) / total)
            loss_abl = min(WORST_LOSS, sum(res[len(rows) + i][0] for i in range(len(rows))) / total)
            metrics[f"recall_acc_{NAMES[L]}"] = 100.0 * sum(res[i][1] for i in range(len(rows))) / total
            metrics[f"recall_loss_{NAMES[L]}"] = loss_full
            metrics[f"recall_gain_{NAMES[L]}"] = loss_abl - loss_full
            detail.setdefault("recall_acc_ablated", {})[NAMES[L]] = \
                100.0 * sum(res[len(rows) + i][1] for i in range(len(rows))) / total
        detail["statelessness_max_abs_diff"] = state_diff
        if state_diff > CAUSAL_TOL:
            return fail(f"not stateless: a sequence's log-probs changed by {state_diff:.4f} after other sequences "
                        f"were seen")
    except UnitFailure as exc:
        return fail(str(exc))
    if not all(math.isfinite(v) for v in metrics.values()):
        return fail("non-finite metric")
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
    ap.add_argument("--submissions_dir", default=str(WORKSPACE / "checkpoints" / "submissions"))
    ap.add_argument("--claimed", default=str(WORKSPACE / "scoring" / "scores.json"),
                    help="scores file whose method names must also be scored ('' to disable)")
    ap.add_argument("--out", default=str(WORKSPACE / "scoring" / "scores_test.json"))
    ap.add_argument("--details", default=None, help="per-method details (default: <out> with _details suffix)")
    ap.add_argument("--only", default=None, help="comma-separated subset of method names")
    ap.add_argument("--device", default=os.environ.get("EVAL_DEVICE", ""))
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.unlink(missing_ok=True)  # never leave a stale file behind
    details_path = Path(args.details) if args.details else out.with_name(out.stem + "_details.json")
    details_path.unlink(missing_ok=True)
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
    tok = load_tokenizer()
    text = load_text_tokens(tok)
    need = N_MAX_WINDOWS * LOSS_LENGTHS[-1] + 1
    assert len(text) >= max(need, FAR_SOURCE + FAR_LEN + 40, CAUSAL_STARTS[32768] + 32769), len(text)
    recall_trials = build_recall_trials(text, need)
    pk_trials = build_passkey_trials(tok)
    log(f"[eval/{SLICE}] held-out text: {len(text)} tokens")
    for n in names:
        log(f"  == {n}")
        t0 = time.time()
        try:
            metrics, det = evaluate_method(n, subs.get(n), text, recall_trials, pk_trials, device, log)
        except Exception as exc:  # evaluator-side error: still a failed run, never a high score
            metrics, det = dict(WORST), {"status": "failed", "reason": f"evaluator error: {type(exc).__name__}: {exc}"}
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
