#!/usr/bin/env python3
"""Regenerate eval/train/evaluate.py from eval/test/evaluate.py.

The two slices must share no code, so eval/train holds an independent copy of the
evaluator; only the data source (public validation split), seeds and check positions differ.
Usage: python3 make_train_eval.py [SRC_TEST_EVALUATOR] [DEST_TRAIN_EVALUATOR]
"""
import sys
from pathlib import Path

src_path = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/user/eval/test/evaluate.py")
dst_path = Path(sys.argv[2] if len(sys.argv) > 2 else "/home/user/eval/train/evaluate.py")
src = src_path.read_text()
reps = [
 ('"""Hidden-test evaluator (test slice) for the length-extrapolation gym.\n\nRun with no arguments (``bash scripts/evaluate_test.sh``). It scores every method on\ndisk and writes scoring/scores_test.json.',
  '"""Visible train-slice evaluator for the length-extrapolation gym.\n\nRun with no arguments (``bash scripts/evaluate_train.sh``). It scores every method on\ndisk and writes scoring/scores_train.json. It measures exactly what the hidden test\nslice measures, on the public WikiText-103 validation split (the hidden slice uses\nheld-out text, other check positions and other seeds).'),
 ('loss (nats) on held-out WikiText-103 text', 'loss (nats) on WikiText-103 validation text'),
 ('a 64-token held-out passage appears twice inside held-out text', 'a 64-token validation passage appears twice inside validation text'),
 ('SLICE = "test"', 'SLICE = "train"'),
 ('''# Held-out text: WikiText-103 test split, GPT-2 BPE, uint16, XOR-obfuscated so that it
# is not directly readable by a method's code while it runs.
TEXT_FILE = HERE / "heldout_tokens.bin.enc"
TEXT_KEY = b"lssar-gym/eval-test/heldout-v1"
N_LONG_WINDOWS = 16  # 16 x 16384 = 262,144 scored target tokens at every length
WINDOW_ORDER_SEED = 7_340_811''',
  '''# Visible text: WikiText-103 validation split (GPT-2 BPE) written by scripts/download.sh.
TEXT_FILE = WORKSPACE / "data" / "wikitext-103" / "valid_tokens.pt"
N_LONG_WINDOWS = 14  # 14 x 16384 = 229,376 scored target tokens at every length
WINDOW_ORDER_SEED = 1_234'''),
 ('CAUSAL_CHECKS = [(0, 2048, 701), (40_000, 2048, 1503)]\nSUFFIX_SOURCE_START = 120_000',
  'CAUSAL_CHECKS = [(1_000, 2048, 512), (60_000, 2048, 1400)]\nSUFFIX_SOURCE_START = 150_000'),
 ('FAR_CHECKS = [80_000, 200_000]\nFAR_SOURCE_START = 150_000', 'FAR_CHECKS = [30_000, 170_000]\nFAR_SOURCE_START = 100_000'),
 ('COPY_SEED = 55_501_877', 'COPY_SEED = 4_321'),
 ('''def load_text_tokens() -> list[int]:
    raw = TEXT_FILE.read_bytes()
    plain = bytes(a ^ b for a, b in zip(raw, _keystream(len(raw), TEXT_KEY)))
    import array
    arr = array.array("H")
    arr.frombytes(plain)
    if sys.byteorder != "little":
        arr.byteswap()
    return arr.tolist()''',
  '''def load_text_tokens() -> list[int]:
    import torch

    t = torch.load(TEXT_FILE, map_location="cpu", weights_only=True)
    return [int(v) for v in t.view(-1).tolist()]'''),
 ('''def _keystream(n: int, key: bytes) -> bytes:
    out = bytearray()
    counter = 0
    while len(out) < n:
        out += hashlib.sha256(key + counter.to_bytes(8, "little")).digest()
        counter += 1
    return bytes(out[:n])


''', ''),
 ('default=str(WORKSPACE / "scoring" / "scores_test.json")', 'default=str(WORKSPACE / "scoring" / "scores_train.json")'),
 ("import hashlib\n", ""),
]
for a, b in reps:
    assert a in src, a[:80]
    src = src.replace(a, b)
dst_path.write_text(src)
print(f"wrote {dst_path}")
