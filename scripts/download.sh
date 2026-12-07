#!/bin/bash
# Fetch every external artifact the gym needs (run on a machine with internet; compute
# nodes have none). Idempotent.
#
#   data/tokenizer/                      GPT-2 BPE tokenizer files (huggingface.co/gpt2)
#   data/downloads/wikitext-103/*.parquet WikiText-103 (raw, v1) train, validation and test
#                                         shards (huggingface.co/datasets/Salesforce/wikitext)
#
# Tokenization runs on the compute node in scripts/reproduce.sh. This script only
# downloads. Training uses the train split; the public validation + test splits form the
# visible evaluation slice (eval/train/). The independent hidden corpus is tracked
# exclusively in eval/test/.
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

echo "=== WikiText-103 (raw v1) train + validation + test parquet ==="
for rel in train-00000-of-00002.parquet train-00001-of-00002.parquet validation-00000-of-00001.parquet \
           test-00000-of-00001.parquet; do
    if [ ! -s "$RAW_DIR/$rel" ]; then
        curl -fsSL --retry 3 -o "$RAW_DIR/$rel" \
            "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1/$rel"
        echo "downloaded $rel"
    fi
done

ls -lh "$TOK_DIR" "$RAW_DIR"
