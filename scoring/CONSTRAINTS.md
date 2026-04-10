# Scientist Constraints

These constraints define what must remain fixed when trying to improve on the reproduced results. Improvement must come from better long-context modeling behavior, not from changing the evaluation problem.

## Task

- The task is autoregressive language modeling with next-token prediction.
- A method is evaluated on the same checkpoint at multiple inference context lengths.
- Training at the target long-context evaluation lengths is not allowed for the length-extrapolation score.

## Model And Budget

- Compared methods must use the same model scale or clearly report the scale difference.
- Compared methods must use the same tokenizer, training context length, optimizer budget, and validation data.
- Starting from weights already trained or fine-tuned at the evaluated long contexts is not allowed unless every compared method uses the same initialization and this deviation is explicitly documented.

## Data

- Use a held-out validation split that is not part of the training data.
- If substituting a smaller corpus for the paper's full corpus, use the same substitute for all compared methods.
- Do not use validation examples for hyperparameter search unless the same tuning budget is available to all methods.

## Evaluation Protocol

- Evaluate validation loss at 1K, 2K, 4K, and 8K tokens using the same model weights at all lengths.
- Do not fine-tune, continue training, or alter the checkpoint between evaluation lengths.
- Keep preprocessing consistent between training and evaluation.
- Report `loss_range_1k_to_8k` together with `val_loss_1k` so both extrapolation and training-length quality are visible.

## Compliance Checklist

- [x] Training length is shorter than the longest evaluation length.
- [x] Evaluation uses the same model weights at all context lengths.
- [x] The same validation data is used for compared methods.
- [x] The reproduced gym score includes both a benefit metric (`loss_range_1k_to_8k`) and a constraint metric (`val_loss_1k`).
