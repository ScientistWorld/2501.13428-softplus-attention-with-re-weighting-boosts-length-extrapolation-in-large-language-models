#!/usr/bin/env python3
"""Regenerate eval/train/evaluate.py from eval/test/evaluate.py.

The two slices must share no code, so eval/train holds an independent copy of the
evaluator; only the data source, seeds, check positions and the passkey template differ.
"""
from pathlib import Path

src = Path("/home/user/eval/test/evaluate.py").read_text()
reps = [
 ('"""Hidden-test evaluator (test slice) for the length-extrapolation gym.\n\nRun with no arguments (``bash scripts/evaluate_test.sh``). It scores every method on\ndisk and writes scoring/scores_test.json.',
  '"""Visible train-slice evaluator for the length-extrapolation gym.\n\nRun with no arguments (``bash scripts/evaluate_train.sh``). It scores every method on\ndisk and writes scoring/scores_train.json. It measures exactly what the hidden test\nslice measures, on the public WikiText-103 validation split and a public passkey\ntemplate (the hidden slice uses held-out text and a different template).'),
 ('on held-out WikiText-103 text', 'on WikiText-103 validation text'),
 ('a 64-token passage of held-out text appears twice inside natural\n                        held-out text', 'a 64-token passage of validation text appears twice inside natural\n                        validation text'),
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
 ('''# Passkey retrieval (hidden template; eval/train uses a different one).
TOKENIZER_FILE = HERE / "gpt2_tokenizer.json"
PASSKEY_TRIALS = 200
PASSKEY_SEED = 90_210_517
PK_INTRO = ("Below is a long passage that hides one important number. Read it carefully and keep "
            "the number in mind, because you will be asked to repeat it at the end.\\n")
PK_FILLER = " The river runs down to the sea. The hills are covered in snow. The birds fly south in autumn. The days grow short."
PK_NEEDLE = " The secret number is {key}. Remember it. {key} is the secret number."
PK_QUESTION = "\\nWhat is the secret number? The secret number is"''',
  '''# Passkey retrieval: the Landmark-Attention format used by the paper's authors
# (Mohtashami & Jaggi, 2023). The hidden test slice uses a different template.
TOKENIZER_FILE = WORKSPACE / "data" / "tokenizer" / "tokenizer.json"
PASSKEY_TRIALS = 200
PASSKEY_SEED = 1_234
PK_INTRO = ("There is an important info hidden inside a lot of irrelevant text. Find it and memorize "
            "them. I will quiz you about the important information there.\\n")
PK_FILLER = " The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again."
PK_NEEDLE = " The pass key is {key}. Remember it. {key} is the pass key."
PK_QUESTION = "\\nWhat is the pass key? The pass key is"'''),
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
Path("/home/user/eval/train/evaluate.py").write_text(src)
print("wrote eval/train/evaluate.py")
