# Evaluation Targets

## Primary: Length Extrapolation
The main claim of LSSAR is that it maintains stable validation loss as sequence length increases beyond the training length.
- **Metric**: Validation loss at sequence lengths 1K, 2K, 4K, 8K (lower is better)
- **Evaluation**: Train at 1K tokens, evaluate at 1K, 2K, 4K, 8K tokens. Loss should remain relatively constant for LSSAR while increasing sharply for Softmax.

## Constraint: Training-Length Performance
LSSAR should not sacrifice performance at the training sequence length.
- **Metric**: Validation loss at 1K tokens (lower is better)
- **Evaluation**: Must be competitive with or better than Softmax at the training length.

## Constraint: Numerical Stability
The attention mechanism must train without NaN/Inf issues.
- **Metric**: No NaN/Inf in loss values during training.
- **Evaluation**: Monitor loss values during training.

## Ablation: p Parameter Study
The sharpening power parameter p should be validated.
- **Metric**: Validation loss at various p values (3, 7, 15)
- **Evaluation**: Test multiple p values to confirm p=15 is optimal for length extrapolation.

## Compliance Checklist
- [ ] Length extrapolation measured at 1K, 2K, 4K, 8K with same model weights
- [ ] Training-length (1K) performance competitive with Softmax baseline
- [ ] No NaN/Inf during training
- [ ] p parameter tested (confirm p=15 optimal)
- [ ] Same model architecture used for both LSSAR and baseline comparison
