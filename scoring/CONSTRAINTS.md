# Scientist Constraints

## Model
The scientist must use a GPT-2 style transformer (similar architecture to GPT-2 small/medium/large) with RoPE positional embeddings. The paper's contribution is the LSSAR attention mechanism, not the model architecture. Using a fundamentally different architecture (Mamba, RWKV, etc.) is out of scope.

- **Architecture**: Transformer decoder with RoPE, pre-norm, GELU FFN
- **Model sizes**: GPT-2-small (~45M), GPT-2-medium (~124M), GPT-2-large (~355M) are acceptable
- **Attention**: Must use LSSAR or a variant of it. Replacing the attention mechanism entirely is out of scope.

## Data
Must use a language modeling dataset for pre-training. The paper uses FineWeb-10B, but smaller datasets (OpenWebText, Falcon-RefinedWeb) are acceptable as long as:
- The dataset is for language modeling (predicting next token)
- Training is done from scratch or from GPT-2 pretrained weights
- Evaluation is on held-out validation data, not training data

## Training Procedure
- Train at sequence length 1024 tokens (or equivalent). Training at longer lengths invalidates the length extrapolation claim.
- Use the same training steps/hyperparameters when comparing LSSAR to baselines.

## Evaluation Protocol
- Length extrapolation: Evaluate validation loss at 1K, 2K, 4K, 8K tokens using the SAME model weights (no fine-tuning at longer lengths).
- Passkey retrieval: Average accuracy over 100 random trials per context length.
- Same validation data used for all methods being compared.

## Compliance Checklist
- [ ] Model is GPT-2 style transformer with RoPE
- [ ] Attention uses LSSAR or variant (not fully replaced with different mechanism)
- [ ] Training at sequence length ≤ 1024 tokens
- [ ] Evaluation uses same model weights at all context lengths (no fine-tuning at longer lengths)
- [ ] Same validation set used for all comparisons
