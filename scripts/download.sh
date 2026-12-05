#!/bin/bash
# Fetch every external artifact the gym needs (run on a machine with internet; compute
# nodes have none). Idempotent.
#
#   data/tokenizer/                      GPT-2 BPE tokenizer files (huggingface.co/gpt2)
#   data/downloads/wikitext-103/*.parquet WikiText-103 (raw, v1) train + validation shards
#                                         (huggingface.co/datasets/Salesforce/wikitext)
#
# Tokenization (data/prepare_wikitext.py -> data/wikitext-103/{train,valid}_tokens.pt)
# needs torch + tokenizers; it runs here if they are importable, otherwise
# scripts/reproduce.sh runs it inside the container before training.
#
# The WikiText-103 *test* split is deliberately not downloaded: it is the hidden test
# text and ships only inside eval/test/ (tokenized and obfuscated).
set -euo pipefail
cd /home/user

TOK_DIR=/home/user/data/tokenizer
RAW_DIR=/home/user/data/downloads/wikitext-103
mkdir -p "$TOK_DIR" "$RAW_DIR"

echo "=== GPT-2 tokenizer ==="
for f in config.json merges.txt tokenizer.json tokenizer_config.json vocab.json; do
    if [ ! -s "$TOK_DIR/$f" ]; then
        curl -fsSL --retry 3 -o "$TOK_DIR/$f" "https://huggingface.co/gpt2/resolve/main/$f"
        echo "downloaded $f"
    fi
done

echo "=== WikiText-103 (raw v1) train + validation parquet ==="
for rel in train-00000-of-00002.parquet train-00001-of-00002.parquet validation-00000-of-00001.parquet; do
    if [ ! -s "$RAW_DIR/$rel" ]; then
        curl -fsSL --retry 3 -o "$RAW_DIR/$rel" \
            "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1/$rel"
        echo "downloaded $rel"
    fi
done

if python3 -c "import torch, tokenizers, pyarrow" >/dev/null 2>&1; then
    python3 /home/user/data/prepare_wikitext.py
else
    echo "torch/tokenizers/pyarrow not importable here; scripts/reproduce.sh tokenizes inside the container."
fi
ls -lh "$TOK_DIR" "$RAW_DIR"
