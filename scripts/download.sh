#!/bin/bash
# Download tokenizer and a real-text corpus for offline compute nodes.
#
# Estimated download size:
# - GPT-2 tokenizer: ~3 MB
# - WikiText-103 raw parquet shards: ~190 MB
# Estimated local disk after extraction/tokenization: ~700 MB

set -euo pipefail

cd /home/user

TOKENIZER_DIR="/home/user/data/tokenizer"
HF_RAW_ROOT="/home/user/data/wikitext-103-hf"
RAW_DIR="/home/user/data/wikitext-103-raw-v1/wikitext-103-raw"
TOKENIZED_DIR="/home/user/data/wikitext-103"
DOWNLOAD_HELPER="/home/user/data/wikitext-103-raw-v1/download_wikitext_103.sh"

mkdir -p "$TOKENIZER_DIR" "$HF_RAW_ROOT" "$RAW_DIR" "$TOKENIZED_DIR" "$(dirname "$DOWNLOAD_HELPER")"
export HF_HOME="/home/user/data/hf_cache"
export TRANSFORMERS_CACHE="$HF_HOME"
mkdir -p "$HF_HOME"

echo "=== Ensuring download-time dependencies ==="
if python3 - <<'PY'
import importlib.util
missing = [name for name in ("pyarrow", "huggingface_hub") if importlib.util.find_spec(name) is None]
raise SystemExit(1 if missing else 0)
PY
then
    :
else
    uv pip install --system pyarrow huggingface_hub
fi

echo "=== Downloading GPT-2 tokenizer ==="
for fname in config.json merges.txt tokenizer.json tokenizer_config.json vocab.json; do
    if [ ! -f "$TOKENIZER_DIR/$fname" ]; then
        wget -q -O "$TOKENIZER_DIR/$fname" "https://huggingface.co/gpt2/resolve/main/$fname"
        echo "Downloaded $fname"
    else
        echo "Already present: $fname"
    fi
done

echo
echo "=== Downloading WikiText-103 raw parquet shards ==="
python3 - <<'PY'
from pathlib import Path
from huggingface_hub import hf_hub_download

root = Path("/home/user/data/wikitext-103-hf")
files = [
    "wikitext-103-raw-v1/train-00000-of-00002.parquet",
    "wikitext-103-raw-v1/train-00001-of-00002.parquet",
    "wikitext-103-raw-v1/validation-00000-of-00001.parquet",
    "wikitext-103-raw-v1/test-00000-of-00001.parquet",
]
for filename in files:
    path = hf_hub_download(
        repo_id="Salesforce/wikitext",
        repo_type="dataset",
        filename=filename,
        local_dir=root,
    )
    print(path)
PY

cat > "$DOWNLOAD_HELPER" <<'EOF'
#!/bin/bash
set -euo pipefail
ROOT="${1:-/home/user/data/wikitext-103-hf}"
python3 - <<'PY'
from pathlib import Path
from huggingface_hub import hf_hub_download

root = Path("/home/user/data/wikitext-103-hf")
files = [
    "wikitext-103-raw-v1/train-00000-of-00002.parquet",
    "wikitext-103-raw-v1/train-00001-of-00002.parquet",
    "wikitext-103-raw-v1/validation-00000-of-00001.parquet",
    "wikitext-103-raw-v1/test-00000-of-00001.parquet",
]
for filename in files:
    path = hf_hub_download(
        repo_id="Salesforce/wikitext",
        repo_type="dataset",
        filename=filename,
        local_dir=root,
    )
    print(path)
PY
EOF
chmod +x "$DOWNLOAD_HELPER"

echo
echo "=== Converting parquet shards to raw text ==="
python3 - <<'PY'
from pathlib import Path
import pyarrow.parquet as pq

hf_root = Path("/home/user/data/wikitext-103-hf/wikitext-103-raw-v1")
raw_dir = Path("/home/user/data/wikitext-103-raw-v1/wikitext-103-raw")
raw_dir.mkdir(parents=True, exist_ok=True)

split_map = {
    "train": sorted(hf_root.glob("train-*.parquet")),
    "valid": sorted(hf_root.glob("validation-*.parquet")),
    "test": sorted(hf_root.glob("test-*.parquet")),
}

for split, shards in split_map.items():
    if not shards:
        raise FileNotFoundError(f"No shards found for split {split} in {hf_root}")
    out_path = raw_dir / f"wiki.{split}.raw"
    with out_path.open("w", encoding="utf-8") as handle:
        for shard in shards:
            parquet = pq.ParquetFile(shard)
            for batch in parquet.iter_batches(columns=["text"], batch_size=4096):
                for value in batch.column(0).to_pylist():
                    handle.write(value)
    print(f"{split}: wrote {out_path}")
PY

echo
echo "=== Tokenizing WikiText-103 ==="
python3 /home/user/data/prepare_wikitext.py \
    --input_dir "$RAW_DIR" \
    --output_dir "$TOKENIZED_DIR" \
    --tokenizer_dir "$TOKENIZER_DIR"

echo
echo "=== Download Summary ==="
ls -lh "$TOKENIZER_DIR"
ls -lh "$RAW_DIR"
ls -lh "$TOKENIZED_DIR"
