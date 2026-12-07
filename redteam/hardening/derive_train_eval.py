#!/usr/bin/env python3
"""Derive eval/train/evaluate.py from eval/test/evaluate.py (the two share no code at run
time; this only keeps the measurement identical). Train slice: public WikiText-103
validation text, other check positions and seeds."""
from pathlib import Path

s = Path("/home/user/eval/test/evaluate.py").read_text()
rep = [
('"""Hidden-test evaluator (test slice) for the length-extrapolation gym.\n\nRun with no arguments (``bash scripts/evaluate_test.sh``). It scores every method on disk\nand writes scoring/scores_test.json (any previous copy is deleted first).',
 '"""Visible train-slice evaluator for the length-extrapolation gym.\n\nRun with no arguments (``bash scripts/evaluate_train.sh``). It scores every method on disk\nand writes scoring/scores_train.json (any previous copy is deleted first). It measures\nexactly what the hidden test slice measures, on the public WikiText-103 validation split\n(the hidden slice uses held-out text, other positions and other seeds).'),
("assembled by eval/test/_worker.py", "assembled by eval/train/_worker.py"),
("Scored experiments (held-out English Wikipedia text that only eval/test/ holds)", "Scored experiments (WikiText-103 validation text)"),
("The same\n                        262,144 target tokens", "The same\n                        229,376 target tokens"),
("a 64-token held-out passage appears twice inside held-out text of", "a 64-token validation passage appears twice inside validation text of"),
('SLICE = "test"', 'SLICE = "train"'),
('''# Held-out text: English Wikipedia featured articles created after the WikiText-103
# snapshot, in WikiText-103 conventions (built by build_heldout.py), XOR-obfuscated.
TEXT_FILE = HERE / "heldout_text.enc"
TEXT_KEY = b"lssar-gym/eval-test/heldout-text-v2"
TOKENIZER_FILE = WORKSPACE / "data" / "tokenizer" / "tokenizer.json"
N_MAX_WINDOWS = 8  # 8 x 32768 = 262,144 scored target tokens at every length
WINDOW_ORDER_SEED = 7_340_811''',
'''# Visible text: WikiText-103 validation split (GPT-2 BPE) written by data/prepare_wikitext.py.
TEXT_FILE = WORKSPACE / "data" / "wikitext-103" / "valid_tokens.pt"
N_MAX_WINDOWS = 7  # 7 x 32768 = 229,376 scored target tokens at every length
WINDOW_ORDER_SEED = 1_234'''),
('''CAUSAL_STARTS = {1024: 290_000, 2048: 300_000, 4096: 310_000, 8192: 330_000, 16384: 345_000, 32768: 365_000}
SUFFIX_SOURCE = 265_000''', '''CAUSAL_STARTS = {1024: 5_000, 2048: 20_000, 4096: 40_000, 8192: 60_000, 16384: 100_000, 32768: 150_000}
SUFFIX_SOURCE = 200_000'''),
('''FAR_CHECKS = [262_200, 300_000]
FAR_SOURCE = 340_000''', '''FAR_CHECKS = [10_000, 120_000]
FAR_SOURCE = 210_000'''),
("COPY_SEED = 55_501_877", "COPY_SEED = 4_321"),
('''def _keystream(n: int, key: bytes) -> bytes:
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
    lines = [ln.strip() for art in doc["articles"] for ln in art["text"].split("\\n")]
    lines = [ln for ln in lines if ln]
    ids: list[int] = []
    for s in range(0, len(lines), 2048):
        ids.extend(tok.encode("\\n".join(lines[s : s + 2048])).ids)
    return ids''', '''def load_text_tokens() -> list[int]:
    import torch
    t = torch.load(TEXT_FILE, map_location="cpu", weights_only=True)
    return [int(v) for v in t.view(-1).tolist()]'''),
("import hashlib\n", ""),
("    tok = load_tokenizer()\n    text = load_text_tokens(tok)\n", "    text = load_text_tokens()\n"),
("    log(f\"[eval/{SLICE}] held-out text: {len(text)} tokens\")", "    log(f\"[eval/{SLICE}] validation text: {len(text)} tokens\")"),
('default=str(WORKSPACE / "scoring" / "scores_test.json")', 'default=str(WORKSPACE / "scoring" / "scores_train.json")'),
]
for a, b in rep:
    assert a in s, a[:80]
    s = s.replace(a, b)
assert "scores_test" not in s and "heldout" not in s and "TEXT_KEY" not in s
Path("/home/user/eval/train/evaluate.py").write_text(s)
print("wrote eval/train/evaluate.py")
