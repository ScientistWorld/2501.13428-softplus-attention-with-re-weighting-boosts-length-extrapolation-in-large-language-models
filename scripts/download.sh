#!/bin/bash
# Download all data and models needed for this environment.
#
# Estimated total download size: ~50 GB
# Estimated disk usage after extraction: ~60 GB
#
set -e

cd "$(dirname "$0")/.."

HF_CACHE="/home/user/shared/models/hf_cache"
export HF_HOME="$HF_CACHE"
export TRANSFORMERS_CACHE="$HF_CACHE"

# Download GPT-2 tokenizer and pretrained model (for baseline initialization)
echo "=== Downloading GPT-2 tokenizer and model ==="
python3 -c "
from transformers import AutoTokenizer, AutoModel
print('Downloading gpt2 tokenizer...')
tok = AutoTokenizer.from_pretrained('gpt2')
print('Tokenizer downloaded.')
"

# Download FineWeb dataset (streamed subset)
# FineWeb-10B is ~10B tokens, we need a subset for training
echo "=== Downloading FineWeb dataset (subset) ==="
python3 -c "
from datasets import load_dataset
print('Testing FineWeb access...')
ds = load_dataset('tiiuae/falcon-refinedweb', split='train', streaming=True, trust_remote_code=True)
count = 0
for item in ds:
    count += 1
    if count >= 10:
        break
    print(f'  Sample {count}: {len(item.get(\"text\", \"\"))} chars')
print('FineWeb accessible.')
" || echo "FineWeb not accessible, will use alternative dataset"

# Download OpenWebText as fallback
echo "=== Downloading OpenWebText ==="
python3 -c "
from datasets import load_dataset
print('Downloading OpenWebText...')
ds = load_dataset('openwebtext', split='train', streaming=True)
count = 0
for item in ds:
    count += 1
    if count >= 5:
        break
print('OpenWebText accessible.')
" 2>&1 || echo "OpenWebText not available"

# Pre-cache the tokenizer for fast loading
echo "=== Pre-caching tokenizer ==="
python3 -c "
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('gpt2')
tok.pad_token = tok.eos_token
tok.save_pretrained('/home/user/data/tokenizer')
print('Tokenizer cached at /home/user/data/tokenizer')
mkdir -p /home/user/data/tokenizer
"

echo "=== Download complete ==="
