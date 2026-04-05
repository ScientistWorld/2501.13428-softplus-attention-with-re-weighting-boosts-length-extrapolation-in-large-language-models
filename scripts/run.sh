#!/bin/bash
# Job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access (but data should already be downloaded/cached)

set -e

cd /home/user

echo "=== GPU Info ==="
python3 -c "import torch; print('CUDA:', torch.cuda.is_available()); print('Devices:', torch.cuda.device_count()); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')" 2>&1

echo ""
echo "=== Environment ==="
python3 -c "import transformers; print('transformers:', transformers.__version__)"
python3 -c "import tokenizers; print('tokenizers:', tokenizers.__version__)"
python3 -c "import numpy; print('numpy:', numpy.__version__)"
python3 -c "from method.gpt_lssar import create_model; m = create_model('lssar', model_size='gpt2-s'); print('LSSAR model: OK, params:', sum(p.numel() for p in m.parameters())/1e6, 'M')" 2>&1

echo ""
echo "=== Step 1: Generate Synthetic Data ==="
# Generate synthetic data if not already present
if [ ! -f /home/user/data/synthetic/all_tokens.pt ]; then
    mkdir -p /home/user/data/synthetic
    python3 /home/user/data/generate_synthetic_data.py \
        --output_dir=/home/user/data/synthetic \
        --num_sequences=50000 \
        --min_words=8000 \
        --max_words=10000 \
        --seed=42 \
        2>&1 | tee /home/user/logs/synth_data_gen.log
    echo "Synthetic data generated."
else
    echo "Synthetic data already exists, skipping generation."
fi

echo ""
echo "=== Step 2: Train LSSAR Model ==="
LSSAR_CKPT_DIR="/home/user/checkpoints/lssar_gpt2_s"
mkdir -p "$LSSAR_CKPT_DIR"

python3 -m method.train \
    --model_type="lssar" \
    --model_size="gpt2-s" \
    --p=15.0 \
    --seq_len=1024 \
    --batch_size=8 \
    --max_steps=1500 \
    --eval_every=300 \
    --save_every=500 \
    --lr=1e-4 \
    --warmup_steps=50 \
    --seed=42 \
    --tokens_path=/home/user/data/synthetic/all_tokens.pt \
    --checkpoint_dir="$LSSAR_CKPT_DIR" \
    --output_dir="$LSSAR_CKPT_DIR" \
    2>&1 | tee "$LSSAR_CKPT_DIR/train.log"

LSSAR_BEST=$(ls -t "$LSSAR_CKPT_DIR"/*_best.pt 2>/dev/null | head -1 || ls -t "$LSSAR_CKPT_DIR"/*.pt 2>/dev/null | head -1)
echo "LSSAR best checkpoint: $LSSAR_BEST"

echo ""
echo "=== Step 3: Train Softmax Baseline ==="
SOFTMAX_CKPT_DIR="/home/user/checkpoints/softmax_gpt2_s"
mkdir -p "$SOFTMAX_CKPT_DIR"

python3 -m method.train \
    --model_type="softmax" \
    --model_size="gpt2-s" \
    --seq_len=1024 \
    --batch_size=8 \
    --max_steps=1500 \
    --eval_every=300 \
    --save_every=500 \
    --lr=1e-4 \
    --warmup_steps=50 \
    --seed=42 \
    --tokens_path=/home/user/data/synthetic/all_tokens.pt \
    --checkpoint_dir="$SOFTMAX_CKPT_DIR" \
    --output_dir="$SOFTMAX_CKPT_DIR" \
    2>&1 | tee "$SOFTMAX_CKPT_DIR/train.log"

SOFTMAX_BEST=$(ls -t "$SOFTMAX_CKPT_DIR"/*_best.pt 2>/dev/null | head -1 || ls -t "$SOFTMAX_CKPT_DIR"/*.pt 2>/dev/null | head -1)
echo "Softmax best checkpoint: $SOFTMAX_BEST"

echo ""
echo "=== Step 4: Evaluate Models ==="
mkdir -p /home/user/scoring

if [ -n "$LSSAR_BEST" ] && [ -f "$LSSAR_BEST" ]; then
    echo "Evaluating LSSAR model..."
    python3 -c "
import sys, json
sys.path.insert(0, '/home/user')
from eval.evaluate_model import evaluate_model
results = evaluate_model(
    checkpoint_path='$LSSAR_BEST',
    model_type='lssar',
    model_size='gpt2-s',
    p=15.0,
    seq_len=1024,
    max_batches=30,
    n_passkey_trials=100,
)
with open('/home/user/scoring/scores_lssar.json', 'w') as f:
    json.dump(results, f, indent=2)
print('LSSAR results:', json.dumps(results, indent=2))
" 2>&1 | tee "$LSSAR_CKPT_DIR/eval.log"
fi

if [ -n "$SOFTMAX_BEST" ] && [ -f "$SOFTMAX_BEST" ]; then
    echo "Evaluating Softmax model..."
    python3 -c "
import sys, json
sys.path.insert(0, '/home/user')
from eval.evaluate_model import evaluate_model
results = evaluate_model(
    checkpoint_path='$SOFTMAX_BEST',
    model_type='softmax',
    model_size='gpt2-s',
    p=15.0,
    seq_len=1024,
    max_batches=30,
    n_passkey_trials=100,
)
with open('/home/user/scoring/scores_softmax.json', 'w') as f:
    json.dump(results, f, indent=2)
print('Softmax results:', json.dumps(results, indent=2))
" 2>&1 | tee "$SOFTMAX_CKPT_DIR/eval.log"
fi

echo ""
echo "=== All Complete ==="
ls -la /home/user/scoring/
