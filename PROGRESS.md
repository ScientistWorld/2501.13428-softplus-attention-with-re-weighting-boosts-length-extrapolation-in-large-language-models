# Progress

## Current Status
GPU job submitted. Waiting for results. Pipeline: generate synthetic data → train LSSAR (gpt2-s, p=15, 1K seq, 1500 steps) → train Softmax baseline → evaluate both models (length extrapolation + passkey retrieval).

**Last Fix**: Critical: setup.sh used internet access (--index-url to PyTorch). Fixed to use local wheels from /home/user/data/wheels/. All packages downloaded: torch 2.5.1+cu124, transformers 4.40.0, tokenizers 0.19.1, numpy 2.2.6, scipy, tqdm, huggingface_hub, sympy, networkx, jinja2, etc. (~980MB total). Updated container.def to install uv. Updated evaluate.sh argument parsing.

## What Works

### Paper Analysis
- Read and analyzed paper 2501.13428 "Softplus Attention with Re-weighting Boosts Length Extrapolation in LLMs"
- Core contribution: two-stage attention (LSSA + Sharpening) for length extrapolation
- Key claim: LSSAR maintains nearly constant validation loss at 16x training sequence length

### Implementation
1. **LSSAR Attention** (`method/lssar_attention.py`): Full two-stage attention:
   - Stage 1 (LSSA): l2-norm Q/K, Softplus activation, (log d · log N) scale, causal mask, l1-norm
   - Stage 2 (Sharpening): Scale by N, subtract offset O, ReLU^p (p=15), l1-norm
2. **GPT Model** (`method/gpt_lssar.py`): GPT-2 with RoPE + LSSAR, Softmax baseline
3. **Training** (`method/train.py`): Full training loop with pre-tokenized synthetic data
4. **Synthetic Data** (`data/generate_synthetic_data.py`): N-gram based text generator producing ~3B tokens
5. **Evaluation** (`eval/evaluate_model.py`): Length extrapolation + passkey retrieval

### Environment
- Container: CUDA 12.1 runtime base + Python 3.12 (deadsnakes)
- Pre-downloaded wheels in /home/user/data/wheels/: torch 2.6.0+cu124 (733MB), transformers 5.5.0, tokenizers 0.22.2, datasets 4.8.4, accelerate 1.13.0, numpy 2.4.4, scipy 1.17.1, tqdm 4.67.3
- setup.sh installs from local wheels (no network needed on compute node)
- GPT-2 tokenizer at /home/user/data/tokenizer (local)
- HF cache at /home/user/shared/models/hf_cache

## Results
*(Pending GPU training run)*

## Pipeline
1. Container build → setup.sh installs packages from local wheels
2. Generate synthetic data → /home/user/data/synthetic/all_tokens.pt
3. Train LSSAR (gpt2-s, p=15.0, seq_len=1024, 1500 steps)
4. Train Softmax baseline (gpt2-s, seq_len=1024, 1500 steps)
5. Evaluate both models: length extrapolation (1K→8K) + passkey retrieval
6. Write scoring/scores.json

## Remaining
- Submit training job
- Evaluate length extrapolation (1K → 8K)
- Compare with Softmax baseline
- Update scoring/scores.json

## Issues
- HF hub cache unavailable on GPFS → using pre-tokenized synthetic data instead
- Compute nodes have no internet → all packages pre-downloaded as wheels

## Deviations from Paper
- Using GPT-2-small (gpt2-s: 6 layers, 6 heads, 384 dim, ~45M params) instead of GPT-2-124M
- Training 1500 steps instead of full FineWeb-10B training
- Synthetic n-gram data instead of FineWeb-10B text
- Smaller model + synthetic data to fit within GPU budget and avoid data access issues
