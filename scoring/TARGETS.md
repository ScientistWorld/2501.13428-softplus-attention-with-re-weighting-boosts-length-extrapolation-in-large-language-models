# Evaluation Targets

## Primary: Length Extrapolation
The main claim of LSSAR is that it maintains stable validation loss as sequence length increases beyond the training length.
- **Metric**: Validation loss at sequence lengths 1K, 2K, 4K, 8K (lower is better)
- **Evaluation**: Train at 1K tokens, evaluate at 1K, 2K, 4K, 8K tokens. Loss should remain relatively constant for LSSAR while increasing sharply for Softmax.

## Constraint: Training-Length Performance
LSSAR should not sacrifice performance at the training sequence length.
- **Metric**: Validation loss at 1K tokens (lower is better)
- **Evaluation**: Must remain comparable to the matched Softmax baseline trained on the same data and budget.

## Secondary: Passkey Retrieval
The paper also claims improved long-context retrieval.
- **Metric**: Accuracy at 1K, 1.5K, 4K, 8K context lengths (higher is better)
- **Evaluation**: Average over random trials on the same model weights used for language-model evaluation.

## Compliance Checklist
- [ ] Length extrapolation measured at 1K, 2K, 4K, 8K with same model weights
- [ ] Training-length (1K) performance competitive with Softmax baseline
- [ ] Passkey retrieval measured at 1K, 1.5K, 4K, 8K
- [ ] Same model architecture used for both LSSAR and baseline comparison
