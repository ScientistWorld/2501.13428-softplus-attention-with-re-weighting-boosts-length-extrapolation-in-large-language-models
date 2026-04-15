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
WHEELHOUSE="/home/user/data/wheels"

mkdir -p "$TOKENIZER_DIR" "$HF_RAW_ROOT" "$RAW_DIR" "$TOKENIZED_DIR" "$(dirname "$DOWNLOAD_HELPER")" "$WHEELHOUSE"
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

echo
echo "=== Downloading offline Python wheelhouse ==="
python3 -m pip download \
    --dest "$WHEELHOUSE" \
    --only-binary=:all: \
    --implementation cp \
    --python-version 310 \
    --abi cp310 \
    --platform manylinux2014_x86_64 \
    typing_extensions==4.15.0 \
    filelock==3.25.2 \
    fsspec==2026.3.0 \
    jinja2==3.1.6 \
    markupsafe==3.0.3 \
    mpmath==1.4.1 \
    networkx==3.4.2 \
    sympy==1.14.0 \
    numpy==2.2.6 \
    scipy==1.15.3 \
    tqdm==4.67.3 \
    certifi==2026.2.25 \
    charset_normalizer==3.4.7 \
    idna==3.11 \
    urllib3==2.6.3 \
    requests==2.33.1 \
    packaging==26.0 \
    pyyaml==6.0.3 \
    regex==2026.4.4 \
    safetensors==0.7.0 \
    hf_xet==1.4.3 \
    huggingface_hub==0.36.2 \
    tokenizers==0.19.1 \
    transformers==4.40.0 \
    nvidia-cublas-cu12==12.4.5.8 \
    nvidia-cuda-cupti-cu12==12.4.127 \
    nvidia-cuda-nvrtc-cu12==12.4.127 \
    nvidia-cuda-runtime-cu12==12.4.127 \
    nvidia-cudnn-cu12==9.1.0.70 \
    nvidia-cufft-cu12==11.2.1.3 \
    nvidia-curand-cu12==10.3.5.147 \
    nvidia-cusolver-cu12==11.6.1.9 \
    nvidia-cusparse-cu12==12.3.1.170 \
    nvidia-nccl-cu12==2.21.5 \
    nvidia-nvjitlink-cu12==12.4.127 \
    nvidia-nvtx-cu12==12.4.127
python3 -m pip download \
    --dest "$WHEELHOUSE" \
    --no-deps \
    "https://download.pytorch.org/whl/cu124/torch-2.5.1%2Bcu124-cp310-cp310-linux_x86_64.whl"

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
ls -lh "$WHEELHOUSE" | sed -n '1,40p'
ls -lh "$TOKENIZER_DIR"
ls -lh "$RAW_DIR"
ls -lh "$TOKENIZED_DIR"
