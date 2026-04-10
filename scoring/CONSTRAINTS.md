# Scientist Constraints

These constraints define what must remain fixed when trying to improve on the reproduced results. Improvement must come from genuine methodology advances, not from scaling resources.

## Model
The scientist must use a GPT-2 style transformer with RoPE positional embeddings. The paper's contribution is the LSSAR attention mechanism, not the model architecture. Using a fundamentally different architecture (Mamba, RWKV, state space models, etc.) is out of scope.

- **Architecture**: Transformer decoder with pre-norm (RMSNorm), GELU FFN, tied input/output embeddings
- **Model sizes allowed**: GPT-2-small (~45M params, 6 layers, 6 heads, 384 dim), GPT-2-medium (~124M params, 12 layers, 12 heads, 768 dim), GPT-2-large (~355M params, 36 layers, 16 heads, 1024 dim)
- **Positional embeddings**: RoPE (rotary), base=10000, applied per head dimension. Learned absolute positional embeddings are not allowed.
- **Attention**: Must use LSSAR or a documented variant of it (same two-stage structure: normalization + sharpening). Replacing the attention mechanism entirely with linear attention, flash attention variants, or SSM-based mechanisms is out of scope.

## Data
Must use a language modeling (next-token prediction) dataset. The paper uses FineWeb-10B, but smaller datasets are acceptable.

- **Allowed datasets**: FineWeb-10B, WikiText-103, OpenWebText, Falcon-RefinedWeb, or any publicly available language modeling dataset
- **Tokenization**: GPT-2 tokenizer (50257 vocabulary) is recommended; any BPE tokenizer of comparable size is acceptable
- **Training data**: Must train from scratch (random init) or from GPT-2 pretrained weights. Starting from weights already trained at long context lengths is not allowed.
- **Validation data**: Must use a held-out validation split, not training data. The same validation set must be used for all compared methods.
- **Dataset budget**: If using a smaller dataset than FineWeb-10B, both LSSAR and the baseline must use the same dataset.

## Training Procedure
- **Training sequence length**: 1024 tokens. Training at longer sequence lengths (e.g., 2K, 4K, 8K) invalidates the length extrapolation claim — the model has seen longer contexts during training.
- **Optimizer**: AdamW with weight decay ~0.1 is recommended. Must use the same optimizer/hyperparameters for LSSAR and baseline comparisons.
- **Training budget**: Both LSSAR and baseline must be trained for the same number of steps/tokens. Training one method longer is not allowed.
- **Learning rate schedule**: Cosine decay with warmup is recommended. Same schedule for compared methods.

## Evaluation Protocol
- **Length extrapolation**: Evaluate validation loss at 1K, 2K, 4K, 8K tokens using the **same model weights** at all lengths. No fine-tuning or continued training at longer lengths.
- **Passkey retrieval**: Average accuracy over ≥100 random trials per context length. Use the same trained model weights — no fine-tuning for the retrieval task.
- **Same validation data**: All methods being compared must be evaluated on identical validation data.

## Compliance Checklist

- [x] Model is GPT-2 style transformer with RoPE (not Mamba, RWKV, SSM, etc.)
- [x] Attention uses LSSAR two-stage structure (normalization + sharpening)
- [x] Training at sequence length ≤ 1024 tokens
- [x] Evaluation uses same model weights at all context lengths (no fine-tuning at longer lengths)
- [x] Same dataset and training budget used for all compared methods
