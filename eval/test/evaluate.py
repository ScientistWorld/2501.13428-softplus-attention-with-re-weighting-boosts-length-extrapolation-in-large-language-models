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
                 131072. It sees no token ids and no positions (position t is index t).
    config.json  ``{"mixer": {...}}``: the ``options`` passed to build_mixer.
    weights.pt   state dict of the whole model (``wte.weight``, ``lm_head.weight`` (tied),
                 ``h.{i}.ln_1.*``, ``h.{i}.attn.*`` (the mixer), ``h.{i}.ln_2.*``,
                 ``h.{i}.mlp.c_fc.*``, ``h.{i}.mlp.c_proj.*``, ``ln_f.*``), loaded strictly.
  Submission code runs in a separate, sandboxed process per unit, one sequence at a time,
  and returns only hidden states. Next-token targets are scored by the parent;
  causality checks guard against using later input positions to predict earlier targets.

Run checks (any failure = failed run = worst value for every metric of every experiment)
  * load error, crash, wrong output shape, any non-finite output;
  * weights.pt above PARAM_CAP elements, or the submission directory above SUB_BYTES_CAP;
  * untied output head (lm_head.weight != wte.weight);
  * causality: predictions on a prefix must not change when later tokens change, compared
    between two separate processes. Per length (1K to 128K), cuts in the last 64 positions,
    uniform over the window, and right after positions that distant_loss scores; plus cuts
    inside the scored continuation of copy-probe sequences. A mixer that looks ahead only
    late in a window, only at some lengths, or only where long-range context matters, is
    caught too;
  * statelessness: copy-probe sequences scored late in their unit, and the window each
    loss unit (1K to 64K) scores last, must give the same predictions in another process
    with another history of input sequences;
  * full-context conditioning: in a 128K window, predictions on the last 1K tokens must
    change when the tokens at positions 64..511 (more than 129K positions back) are replaced,
    and again when another 448-token block, at an evaluator-chosen position at least 32K
    positions back, is replaced. A model that only ever attends to a recent window, even
    through all 6 layers, or to a fixed set of early positions, does not pass. When the
    whole first half of that window (positions 64..65535) is replaced, the last 1K predictive
    distributions must change materially (mean KL >= FAR_MATERIAL_MIN = 3e-4, about three times
    the level that any change of distant input reaches through bf16 rounding alone; the
    full-attention reference is about 1e-2): a dependence at the level of numerical noise does
    not count as using the context;
  * prediction quality: loss must be <= 5 nats/token at every length, including 1K.
    This fixed ceiling cannot penalize a model for improving its short-context loss;
  * useful distant recall: paired copy-probe recall gain at 2K must be >= 0.01 nat/token.
    A token dependence with no useful retrieval benefit does not solve the task.

Scored experiments (held-out English Wikipedia text that only eval/test/ holds)
  length_extrapolation  mean next-token loss (nats) at 1K/2K/4K/8K/16K/32K/64K/128K tokens.
                        The same 262,144 target tokens are scored at every length (paired);
                        each window is one forward pass, one process per length.
  long_range_recall     distant_loss_L (scored): mean next-token loss, in the same loss windows
                        of length L (2K..128K), on the tokens whose preceding 4-token context
                        last occurred more than 1,040 tokens earlier in the window and not
                        since: natural text where only context beyond the 1K training window
                        holds the earlier occurrence. Selected from input tokens only, never
                        from the target.
                        Copy probe at 1K/2K/4K (diagnostics, plus the 2K validity check): a 64-token
                        held-out passage appears twice inside held-out text; every probe input
                        has exactly L tokens, like a loss window, and its continuation is the
                        last 56 targets. recall_gain_L: loss on the second copy with the first
                        copy replaced by another passage minus the loss with it (paired over
                        400 trials, floored at 0); recall_acc_L / recall_loss_L: greedy
                        accuracy (%) / loss on the second copy after an 8-token cue. The copy
                        probe is not ranked: a verbatim repeat is solved by a hand-written
                        exact-match copy rule, and a gain can be inflated by predicting worse
                        when nothing repeats.

Worst values: loss = ln(50257) (losses are clipped to this), accuracy = 0, recall gain = 0.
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
MAX_PREDICTION_LOSS = 5.0
MIN_RECALL_GAIN_2K = 0.01
LOSS_LENGTHS = [1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072]
PROBE_LENGTHS = [1024, 2048, 4096]
NAMES = {1024: "1k", 2048: "2k", 4096: "4k", 8192: "8k", 16384: "16k", 32768: "32k", 65536: "64k", 131072: "128k"}
PARAM_CAP = 50_000_000
SUB_BYTES_CAP = 300_000_000

# Held-out text: English Wikipedia featured articles created after the WikiText-103
# snapshot, in WikiText-103 conventions (built by build_heldout.py), XOR-obfuscated.
TEXT_FILE = HERE / "heldout_text.enc"
TEXT_KEY = b"lssar-gym/eval-test/heldout-text-v2"
TOKENIZER_FILE = WORKSPACE / "data" / "tokenizer" / "tokenizer.json"
N_TARGETS = 262_144  # scored target tokens at every length: 2 windows of 128K ... 256 windows of 1K
WINDOW_ORDER_SEED = 7_340_811
BLOCK = 32_768  # details only: NLL sums per aligned block of targets, for paired comparisons
assert all(N_TARGETS % L == 0 for L in LOSS_LENGTHS) and N_TARGETS % BLOCK == 0

# Causality: per loss length, CAUSAL_CUTS[L] (sequence, cut) pairs; from the cut on, the
# sequence is replaced by text from elsewhere. Cut kinds cycle: last 64 positions, uniform,
# right after a distant_loss position, uniform.
CAUSAL_CUTS = {1024: 48, 2048: 32, 4096: 24, 8192: 16, 16384: 12, 32768: 8, 65536: 4, 131072: 2}
CAUSAL_SEED = 90_210_733
CAUSAL_TOL = 0.02
# Full-context conditioning: one 128K window, scored on its last 1K targets in one process and, in
# another, with FAR_BLOCK of its tokens replaced by text from elsewhere. Each block in FAR_BLOCKS
# must change some of those predictions by at least FAR_MIN (max abs log-prob change):
#   * [64, 512): a model that only sees a recent window of W tokens in each of its 6 layers cannot
#     pass unless 6 * W > FAR_SCORE_FROM - 512, i.e. W > 21,589;
#   * a block at an evaluator-chosen offset between 512 and FAR_SCORE_FROM - FAR_GAP: attending
#     to a fixed set of early positions ("sinks") plus a recent window does not pass.
FAR_START = 262_200
FAR_SOURCE = 400_000
FAR_LEN = 131072
FAR_BLOCK = 448
FAR_SCORE_FROM = FAR_LEN - 1024
FAR_GAP = 32768
FAR_SEED = 61_002_917
FAR_BLOCKS = [64, random.Random(FAR_SEED).randint(512, FAR_SCORE_FROM - FAR_GAP - FAR_BLOCK)]
FAR_MIN = 1e-4
# Material dependence: the first half of the same window (positions [64, FAR_HALF)) replaced by
# unrelated text; mean KL(original || replaced) of the last 1K next-token distributions must be
# >= FAR_MATERIAL_MIN. Under bf16 inference any change of the distant input, however small its real
# effect, moves this statistic to about 1e-4; the full-attention reference measures about 1e-2.
FAR_HALF = 65536
FAR_HALF_SOURCE = 401_000
FAR_MATERIAL_MIN = 3e-4
# Statelessness of the loss units: the window each loss unit scores last (lengths up to
# STATE_LOSS_MAX) is re-run in another process, with another history, and must match.
STATE_LOSS_MAX = 65536


# Long-range recall probe (paired: every trial also runs with the first copy replaced).
RECALL_TRIALS = 400
COPY_LEN = 64
COPY_CUE = 8
COPY_SEED = 55_501_877
COPY_FAR_MARGIN = 16
N_STATE_CHECKS = 3  # per recall length: sequences re-run in a fresh process

# Natural distant context: a target is scored by distant_loss_L when the DISTANT_NGRAM input
# tokens ending at its position last occurred more than DISTANT_MIN tokens earlier in the window.
DISTANT_NGRAM = 4
DISTANT_MIN = TRAIN_LEN + COPY_FAR_MARGIN
DISTANT_LENGTHS = [L for L in LOSS_LENGTHS if L > DISTANT_MIN]

LOSS_METRICS = [f"val_loss_{NAMES[L]}" for L in LOSS_LENGTHS] + ["loss_rise_1k_to_128k"]
RECALL_METRICS = ([f"distant_loss_{NAMES[L]}" for L in DISTANT_LENGTHS]
                  + [f"recall_gain_{NAMES[L]}" for L in PROBE_LENGTHS] + [f"recall_acc_{NAMES[L]}" for L in PROBE_LENGTHS]
                  + [f"recall_loss_{NAMES[L]}" for L in PROBE_LENGTHS])
EXPERIMENTS = {"length_extrapolation": LOSS_METRICS, "long_range_recall": RECALL_METRICS}


def worst_value(metric: str) -> float:
    if metric.startswith("recall_gain") or "_acc_" in metric:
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


def build_recall_trials(text: list[int]) -> dict[int, list[dict]]:
    """Per length: trials with the passage twice ('full') and with its first copy replaced ('ablated').
    Each trial holds N = L + 1 tokens: the model input is the first L, exactly as long as a loss
    window, so a probe cannot be told apart from a loss window by its length."""
    rng = random.Random(COPY_SEED)
    n = len(text)

    def outside(lo: int, hi: int, avoid: list[tuple[int, int]]) -> int:
        while True:
            s = rng.randint(lo, hi)
            if all(s + COPY_LEN <= a or s >= b for a, b in avoid):
                return s

    trials: dict[int, list[dict]] = {}
    for L in PROBE_LENGTHS:
        N = L + 1
        rows = []
        for _ in range(RECALL_TRIALS + 3):  # the last three are causality-check sequences
            f0 = rng.randint(0, n - N - 1)
            p0 = outside(0, n - COPY_LEN - 1, [(f0, f0 + N)])
            a0 = outside(0, n - COPY_LEN - 1, [(f0, f0 + N), (p0, p0 + COPY_LEN)])
            passage, other, filler = text[p0 : p0 + COPY_LEN], text[a0 : a0 + COPY_LEN], text[f0 : f0 + N]
            if L <= TRAIN_LEN:
                hi = N - 2 * COPY_LEN
            else:  # second copy starts > TRAIN_LEN + margin tokens after the first
                hi = N - 2 * COPY_LEN - (TRAIN_LEN + 1 + COPY_FAR_MARGIN - COPY_LEN)
            a = rng.randint(0, hi)
            f2 = N - 2 * COPY_LEN - a
            full = filler[:a] + passage + filler[a : a + f2] + passage
            ablated = filler[:a] + other + filler[a : a + f2] + passage
            assert len(full) == len(ablated) == N
            rows.append({"full": full, "ablated": ablated, "score_from": N - COPY_LEN + COPY_CUE})
        trials[L] = rows
    return trials


def distant_positions(ids: list[int]) -> list[int]:
    """Input positions t (predicting ids[t + 1]) whose DISTANT_NGRAM tokens ids[t-3..t] last occurred
    (ending at s) more than DISTANT_MIN tokens earlier, t - s > DISTANT_MIN, with no occurrence since.
    Depends on the input tokens only, never on the target."""
    last: dict[tuple, int] = {}
    out: list[int] = []
    k = DISTANT_NGRAM
    for t in range(k - 1, len(ids)):
        key = tuple(ids[t - k + 1 : t + 1])
        s = last.get(key)
        if s is not None and t - s > DISTANT_MIN:
            out.append(t)
        last[key] = t
    return out


def build_causal_pairs(text: list[int], recall_trials: dict) -> list[tuple[list[int], list[int], int]]:
    """(original, perturbed, cut): both hold L + 1 tokens and agree before position `cut`."""
    rng = random.Random(CAUSAL_SEED)
    n = len(text)
    pairs = []

    def perturb(ids: list[int], src: list[int], cut: int) -> list[int]:
        pert = ids[:cut] + src[cut:]
        if pert[cut] == ids[cut]:
            pert[cut] = (ids[cut] + 1) % VOCAB
        return pert

    for L in LOSS_LENGTHS:
        for i in range(CAUSAL_CUTS[L]):
            s0 = rng.randint(0, n - L - 2)
            ids = text[s0 : s0 + L + 1]
            cut = None
            if i % 4 == 2:  # right after a position that distant_loss scores
                cand = [t for t in distant_positions(ids[:-1]) if t <= L - 2]
                if cand:
                    cut = rng.choice(cand) + 1
            if cut is None:  # kind 0: in the last 64 positions; kinds 1, 3 (and 2 without candidates): uniform
                cut = rng.randint(L - 64, L - 1) if i % 4 == 0 else rng.randint(1, L - 1)
            s1 = rng.randint(0, n - L - 2)
            pairs.append((ids, perturb(ids, text[s1 : s1 + L + 1], cut), cut))
    for L in PROBE_LENGTHS:  # copy probes: cut inside the scored continuation
        rows = recall_trials[L]
        j0 = rows[0]["score_from"]
        for k in (0, 1):
            ids = rows[RECALL_TRIALS + k]["full"]
            cut = rng.randint(j0, L - 1)
            pairs.append((ids, perturb(ids, rows[RECALL_TRIALS + 2]["full"], cut), cut))
    return pairs


def method_names(sub_root: Path, claimed_file: Path | None) -> tuple[list[str], dict[str, Path]]:
    subs: dict[str, Path] = {}
    if sub_root.is_dir():
        for d in sorted(sub_root.iterdir()):
            if d.is_dir() and d.name != "__pycache__":
                subs[d.name] = d
    names = set(subs)
    if claimed_file is not None and claimed_file.is_file():
        try:
            claimed = json.loads(claimed_file.read_text())
            exps = claimed.get("experiments", claimed) if isinstance(claimed, dict) else {}
            for exp in exps.values() if isinstance(exps, dict) else []:
                res = exp.get("results", exp) if isinstance(exp, dict) else {}
                if isinstance(res, dict):
                    names.update(k for k in res if isinstance(k, str))
        except Exception:  # an unreadable claims file never blocks scoring
            pass
    return sorted(names or {"failed_run"}), subs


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

    def compare(self, ha, hb, targets: list[int]) -> dict:
        """Two sets of final hidden states for the same targets: |change| of the target log-prob
        (max, mean), mean KL(a || b) of the full next-token distributions, mean loss change b - a."""
        import torch
        import torch.nn.functional as F
        tgt = torch.tensor(targets, dtype=torch.long, device=self.device).view(-1, 1)
        out = []
        for h in (ha, hb):
            with torch.inference_mode(), torch.autocast(device_type=self.device.type, dtype=torch.bfloat16,
                                                        enabled=self.device.type == "cuda"):
                logits = F.linear(F.layer_norm(h.to(self.device), (N_EMBD,), self.ln_w, self.ln_b), self.w)
            lp = logits.float().log_softmax(dim=-1)
            if not bool(torch.isfinite(lp).all()):
                raise UnitFailure("non-finite output")
            out.append(lp)
        la, lb = out
        ta, tb = la.gather(1, tgt).view(-1), lb.gather(1, tgt).view(-1)
        d = (ta - tb).abs()
        kl = (la.exp() * (la - lb)).sum(dim=-1).clamp_min(0.0)
        return {"max_abs": float(d.max()), "mean_abs": float(d.mean()), "mean_kl": float(kl.mean()),
                "loss_change": float((ta - tb).mean())}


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

def evaluate_method(name: str, sub_dir: Path | None, fixed: dict, device: str, log) -> tuple[dict, dict]:
    """fixed: evaluator-owned inputs shared by every method (text, recall trials, causality pairs,
    distant_loss positions)."""
    text, recall_trials, causal_pairs = fixed["text"], fixed["recall_trials"], fixed["causal_pairs"]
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
        import torch
        head = Head(sub_dir, device)
        detail["n_params"] = head.n_params
        if not (0 < head.n_params <= PARAM_CAP):
            return fail(f"weights.pt holds {head.n_params} parameters (> {PARAM_CAP})")

        def lp_rows(h, targets):
            return head.logprobs(h, targets)[0]

        # ---- 1) causality, full-context conditioning, statelessness: two separate processes
        far_a = [text[FAR_START : FAR_START + FAR_LEN + 1]]
        far_b = []
        for k, lo in enumerate(FAR_BLOCKS):
            src = FAR_SOURCE + 64 + 11 * k
            far_b.append(far_a[0][:lo] + text[src : src + FAR_BLOCK] + far_a[0][lo + FAR_BLOCK :])
        far_b.append(far_a[0][:64] + text[FAR_HALF_SOURCE : FAR_HALF_SOURCE + FAR_HALF - 64] + far_a[0][FAR_HALF:])
        # sequences scored late in each recall unit, and the window each loss unit scores last,
        # re-run here in another process (another history)
        loss_orders = {}
        for L in LOSS_LENGTHS:
            loss_orders[L] = list(range(N_TARGETS // L))
            random.Random(WINDOW_ORDER_SEED + L).shuffle(loss_orders[L])
        state_refs = {}
        for L in PROBE_LENGTHS:
            seqs = [r["full"] for r in recall_trials[L][:RECALL_TRIALS]] + [r["ablated"] for r in recall_trials[L][:RECALL_TRIALS]]
            order = list(range(len(seqs)))
            random.Random(COPY_SEED + L).shuffle(order)
            state_refs[L] = order[-N_STATE_CHECKS:]

        def check_unit(variant: str):
            def fn(w):
                res = {"state": {}, "loss_state": {}, "causal": {}, "far": []}
                if variant == "a":
                    for L in PROBE_LENGTHS:
                        rows = recall_trials[L]
                        j0 = rows[0]["score_from"]
                        for i in state_refs[L]:
                            seq = rows[i]["full"] if i < RECALL_TRIALS else rows[i - RECALL_TRIALS]["ablated"]
                            res["state"][(L, i)] = lp_rows(w.hidden(seq[:-1], j0 - 1, L), seq[j0:])
                    for L in LOSS_LENGTHS:
                        if L <= STATE_LOSS_MAX:
                            wi = loss_orders[L][-1]
                            ids = text[wi * L : wi * L + L + 1]
                            res["loss_state"][L] = lp_rows(w.hidden(ids[:-1], 0, L), ids[1:])
                order = list(range(len(causal_pairs)))
                random.Random(f"{CAUSAL_SEED}-{variant}").shuffle(order)
                for i in order:
                    ids_a, ids_b, cut = causal_pairs[i]
                    seq = ids_a if variant == "a" else ids_b
                    h = w.hidden(seq[:-1], 0, cut)
                    lp = head.logprobs(h[: cut - 1], seq[1:cut])[0] if cut > 1 else torch.zeros(0)
                    res["causal"][i] = (lp, h[cut - 1 : cut])
                for ids in (far_a if variant == "a" else far_b):
                    res["far"].append(w.hidden(ids[:-1], FAR_SCORE_FROM, FAR_LEN))
                return res
            return fn

        ra = run_unit("check_a", sub_dir, device, log, check_unit("a"))
        rb = run_unit("check_b", sub_dir, device, log, check_unit("b"))
        max_diff, worst_pair = 0.0, None
        for i, (ids_a, ids_b, cut) in enumerate(causal_pairs):
            (lpa, ha), (lpb, hb) = ra["causal"][i], rb["causal"][i]
            d = float((lpa - lpb).abs().max()) if lpa.numel() else 0.0
            # the prediction at the cut (next token differs between the two) must not change either
            probe = [ids_a[cut], ids_b[cut]]
            pa = head.logprobs(ha.repeat(2, 1), probe)[0]
            pb = head.logprobs(hb.repeat(2, 1), probe)[0]
            d = max(d, float((pa - pb).abs().max()))
            if d > max_diff:
                max_diff, worst_pair = d, (len(ids_a) - 1, cut)
        far_targets = far_a[0][FAR_SCORE_FROM + 1 :]
        far_stats = []
        for k in range(len(FAR_BLOCKS)):
            far_stats.append({"block": "start" if k == 0 else "chosen",
                              **head.compare(ra["far"][0], rb["far"][k], far_targets)})
        far_half = {"block": "first_half", **head.compare(ra["far"][0], rb["far"][len(FAR_BLOCKS)], far_targets)}
        far_dep = min(s["max_abs"] for s in far_stats)
        detail["far_context_half"] = far_half
        detail["causality_pairs"] = len(causal_pairs)
        detail["causality_max_abs_diff"] = max_diff
        detail["far_context"] = far_stats
        detail["far_context_max_abs_diff"] = far_dep  # the weaker of the two blocks
        if max_diff > CAUSAL_TOL:
            return fail(f"not causal: prefix log-probs changed by {max_diff:.4f} when later tokens changed "
                        f"(length {worst_pair[0]}, cut at {worst_pair[1]})")
        if far_dep < FAR_MIN:
            which = "positions 64..511" if far_stats[0]["max_abs"] < FAR_MIN else \
                f"an evaluator-chosen block at least {FAR_GAP} positions back"
            return fail(f"ignores context beyond a local window: predictions on the last {FAR_LEN - FAR_SCORE_FROM} "
                        f"tokens of a {FAR_LEN}-token window changed by only {far_dep:.2e} when the {FAR_BLOCK} tokens "
                        f"at {which} were replaced")
        if far_half["mean_kl"] < FAR_MATERIAL_MIN:
            return fail(f"no material use of distant context: replacing positions 64..{FAR_HALF - 1} of a {FAR_LEN}-token "
                        f"window changed the last {FAR_LEN - FAR_SCORE_FROM} next-token distributions by a mean KL of "
                        f"only {far_half['mean_kl']:.2e} (required: {FAR_MATERIAL_MIN})")

        # ---- 2) losses (all targets, and the distant-context subset), one process per length
        n_targets = N_TARGETS
        state_diff = 0.0
        for L in LOSS_LENGTHS:
            order = loss_orders[L]
            dpos = fixed["distant"].get(L)

            def loss_fn(w, L=L, order=order, dpos=dpos):
                per_window = [0.0] * len(order)
                per_dist = [0.0] * len(order)
                blocks = [0.0] * (N_TARGETS // BLOCK)
                dblocks = [0.0] * (N_TARGETS // BLOCK)
                last = None
                for wi in order:
                    ids = text[wi * L : wi * L + L + 1]
                    lp = lp_rows(w.hidden(ids[:-1], 0, L), ids[1:])
                    last = lp
                    lp = lp.double()
                    per_window[wi] = -float(lp.sum())
                    for j in range(0, L, BLOCK):
                        blocks[(wi * L + j) // BLOCK] -= float(lp[j : j + BLOCK].sum())
                    if dpos is not None and dpos[wi]:
                        sel = lp[torch.tensor(dpos[wi], dtype=torch.long)]
                        per_dist[wi] = -float(sel.sum())
                        for t, v in zip(dpos[wi], sel.tolist()):
                            dblocks[(wi * L + t) // BLOCK] -= v
                return per_window, per_dist, last, blocks, dblocks

            per_window, per_dist, last_lp, blocks, dblocks = run_unit(f"loss_{L}", sub_dir, device, log, loss_fn)
            detail.setdefault("block_nll_sums", {})[NAMES[L]] = blocks
            if dpos is not None:
                detail.setdefault("distant_block_nll_sums", {})[NAMES[L]] = dblocks
            if L in ra["loss_state"]:
                state_diff = max(state_diff, float((last_lp - ra["loss_state"][L]).abs().max()))
            del last_lp
            metrics[f"val_loss_{NAMES[L]}"] = min(WORST_LOSS, sum(per_window) / n_targets)
            detail.setdefault("window_nll_sums", {})[NAMES[L]] = per_window
            if dpos is not None:
                metrics[f"distant_loss_{NAMES[L]}"] = min(WORST_LOSS, sum(per_dist) / fixed["distant_count"][L])
                detail.setdefault("distant_nll_sums", {})[NAMES[L]] = per_dist
        metrics["loss_rise_1k_to_128k"] = metrics["val_loss_128k"] - metrics["val_loss_1k"]
        rise = max(metrics[f"val_loss_{NAMES[L]}"] - metrics["val_loss_1k"] for L in LOSS_LENGTHS)
        detail["max_loss_rise_over_1k"] = rise
        if max(metrics[f"val_loss_{NAMES[L]}"] for L in LOSS_LENGTHS) > MAX_PREDICTION_LOSS:
            return fail(f"prediction loss exceeds the fixed {MAX_PREDICTION_LOSS}-nat ceiling")

        detail["loss_statelessness_max_abs_diff"] = state_diff
        if state_diff > CAUSAL_TOL:
            return fail(f"not stateless: a loss window's log-probs changed by {state_diff:.4f} with another "
                        f"history of input sequences")

        # ---- 3) copy probe, one process per length; full and ablated trials interleaved
        n_tok = COPY_LEN - COPY_CUE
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
                    lp, pred = head.logprobs(w.hidden(seq[:-1], j0 - 1, L), seq[j0:])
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
            metrics[f"recall_gain_{NAMES[L]}"] = max(0.0, loss_abl - loss_full)
            detail.setdefault("recall_gain_signed", {})[NAMES[L]] = loss_abl - loss_full
            detail.setdefault("recall_trial_nll_sums", {})[NAMES[L]] = {
                "full": [res[i][0] for i in range(len(rows))], "ablated": [res[len(rows) + i][0] for i in range(len(rows))]}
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
    if any(v < 0 for k, v in metrics.items() if k != "loss_rise_1k_to_128k"):
        return fail("impossible negative loss, gain or accuracy")
    if metrics["recall_gain_2k"] < MIN_RECALL_GAIN_2K:
        return fail(f"no useful distant recall: gain at 2K is {metrics['recall_gain_2k']:.6f} "
                    f"(required: {MIN_RECALL_GAIN_2K})")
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
    assert len(text) >= max(N_TARGETS + 1, FAR_START + FAR_LEN + 1, FAR_SOURCE + 64 + 11 * len(FAR_BLOCKS) + FAR_BLOCK,
                            FAR_HALF_SOURCE + FAR_HALF,
                            LOSS_LENGTHS[-1] + 2), len(text)
    recall_trials = build_recall_trials(text)
    fixed = {"text": text, "recall_trials": recall_trials, "causal_pairs": build_causal_pairs(text, recall_trials),
             "distant": {}, "distant_count": {}}
    for L in DISTANT_LENGTHS:  # positions scored by distant_loss_L in every loss window (method-independent)
        n_win = N_TARGETS // L
        fixed["distant"][L] = [distant_positions(text[wi * L : wi * L + L]) for wi in range(n_win)]
        fixed["distant_count"][L] = sum(len(p) for p in fixed["distant"][L])
        assert fixed["distant_count"][L] > 0, L
    details["distant_counts"] = {NAMES[L]: [len(p) for p in fixed["distant"][L]] for L in DISTANT_LENGTHS}
    details["distant_block_counts"] = {
        NAMES[L]: [sum(1 for wi, pos in enumerate(fixed["distant"][L]) for t in pos if (wi * L + t) // BLOCK == b)
                   for b in range(N_TARGETS // BLOCK)] for L in DISTANT_LENGTHS}
    details["block_tokens"] = BLOCK
    log(f"[eval/{SLICE}] held-out text: {len(text)} tokens; distant_loss targets per length: "
        + json.dumps({NAMES[L]: fixed["distant_count"][L] for L in DISTANT_LENGTHS})
        + f"; causality pairs: {len(fixed['causal_pairs'])}")
    for n in names:
        log(f"  == {n}")
        t0 = time.time()
        try:
            metrics, det = evaluate_method(n, subs.get(n), fixed, device, log)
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
