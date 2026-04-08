# Progress

## Current Status
GPU job submitted. Waiting for results. Pipeline: inline data gen (2K seq) → train LSSAR (gpt2-s, p=15, 1K seq, 1000 steps) → train Softmax baseline → evaluate both models (length extrapolation + passkey retrieval).

## What Works

### Paper Analysis
- Read and analyzed paper 2501.13428 "Softplus Attention with Re-weighting Boosts Length Extrapolation in LLMs"
- Core contribution: two-stage attention (LSSA + Sharpening) for length extrapolation
- Key claim: LSSAR maintains nearly constant validation loss at 16x training sequence length

### Implementation
1. **LSSAR Attention** (`method/lssar_attention.py`): Full two-stage attention:
   - Stage 1 (LSSA): l2-norm Q/K, Softplus activation, (log d · log N) scale, causal mask, l1-norm, RoPE
   - Stage 2 (Sharpening): Scale by N, subtract offset O, ReLU^p (p=15), l1-norm
2. **GPT Model** (`method/gpt_lssar.py`): GPT-2 with RoPE + LSSAR, Softmax baseline
3. **Training** (`method/train.py`): Full training loop with inline synthetic data generation
4. **Synthetic Data** (`data/generate_synthetic_data.py`): N-gram based text generator
5. **Evaluation** (`eval/evaluate_model.py`): Length extrapolation + passkey retrieval

### Environment
- Container: localimage bootstrap with SIF (Docker archive tar of Ubuntu 22.04)
- pip installed via get-pip.py in %post
- Wheels installed from /home/user/data/wheels/: torch 2.5.1+cu124, transformers, tokenizers, numpy, scipy, tqdm, huggingface_hub
- GPT-2 tokenizer at /home/user/data/tokenizer (local)
- HF cache at /home/user/shared/models/hf_cache

## Results
*(Pending GPU training run)*

## Pipeline
1. Container build → setup.sh installs packages
2. Generate synthetic data inline (2K sequences, ~2M tokens)
3. Train LSSAR (gpt2-s, p=15.0, seq_len=1024, 1000 steps)
4. Train Softmax baseline (gpt2-s, seq_len=1024, 1000 steps)
5. Evaluate both models: length extrapolation (1K→8K) + passkey retrieval
6. Write scoring/scores.json

## Remaining
- Wait for GPU training results
- Evaluate length extrapolation (1K → 8K)
- Compare with Softmax baseline
- Update scoring/scores.json

## Issues Fixed This Session
- RoPE was not being applied in LSSAR attention (fixed: added _rope_cache and _apply_rope to LSSARAttentionFallback)
- N-gram data generation bug: `list(_sg_ngram.keys())[0][:3]` creates tuple not list (fixed: explicit list conversion)
- Container build: localimage bootstrap with SIF (docker archive tar) - use get-pip.py for pip installation
- Git push failed for large files: used shallow clone approach to push only recent small-file commits

## Deviations from Paper
- Using GPT-2-small (gpt2-s: 6 layers, 6 heads, 384 dim, ~45M params) instead of GPT-2-124M
- Training 1000 steps instead of full FineWeb-10B training (18K steps)
- Synthetic n-gram data instead of FineWeb-10B text
- Smaller model + synthetic data to fit within GPU budget and avoid data access issues
