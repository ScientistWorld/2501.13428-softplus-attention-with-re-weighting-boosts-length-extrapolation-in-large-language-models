# Progress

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
3. **Training** (`method/train.py`): Full training loop with synthetic data
4. **Synthetic Data** (`data/generate_synthetic_data.py`): N-gram based text generator producing 50K long sequences (~3B tokens)
5. **Evaluation** (`eval/evaluate_model.py`): Length extrapolation + passkey retrieval

### Environment
- Container: CUDA 12.1 runtime base
- Packages: PyTorch, transformers, tokenizers, numpy, tqdm
- GPT-2 tokenizer and model downloaded to `/home/user/data/`

## Results
*(Pending GPU training)*

## Remaining
- Submit training job: train LSSAR + Softmax on synthetic data
- Evaluate length extrapolation (1K → 8K)
- Compare with Softmax baseline
- Update scoring/scores.json

## Issues
- GPFS HF_HOME cache has no space → using pre-tokenized synthetic data instead of HF streaming
- HF hub unavailable on compute nodes → all data pre-generated locally
- Synthetic data approach: 50K sequences × 8K-10K words each (~3B tokens), n-gram generation

## Deviations from Paper
- Using GPT-2-small (30M params, gpt2-s config: 6 layers, 6 heads, 384 dim) instead of GPT-2-124M
- Training 1500 steps instead of full FineWeb-10B training
- Synthetic n-gram data instead of FineWeb-10B text
- Smaller model + synthetic data to fit within GPU budget and avoid data access issues
