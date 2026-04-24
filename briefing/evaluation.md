# Evaluation

This file defines how success is measured. It intentionally describes the task and metrics without specifying any solution algorithm.

## Primary Metric: Length Extrapolation

- **Metric:** Cross-entropy validation loss evaluated at several inference sequence lengths.
- **Procedure:** Train matched autoregressive language models at a fixed context length, then evaluate the same checkpoints at longer context lengths without any long-context fine-tuning.
- **Reported fields:** `val_loss_1k`, `val_loss_2k`, `val_loss_4k`, `val_loss_8k`, and `loss_range_1k_to_8k`.
- **Success indicator:** `loss_range_1k_to_8k` should be small while `val_loss_1k` remains competitive with the matched reference baseline.

The benchmark split exposes this metric through two different windows:

- `eval/train/`: visible 1K→4K flatness signals
- `eval/test/`: held-out 2K→8K flatness signals plus a hidden slope-consistency diagnostic

## Secondary Paper Targets

The paper also reports long-context retrieval and downstream benchmark results. These remain useful context in `scoring/reference.json`, but the current reproduced gym score uses length extrapolation only because the scaled reproduction did not produce meaningful nonzero retrieval accuracy.

### Long-Context Retrieval

- **Metric:** Accuracy on a needle-in-a-haystack retrieval task.
- **Procedure:** Insert a random passkey at a random position within a long distracting context, then prompt the model to recover it.
- **Reported lengths:** 1K, 1.5K, 4K, and 8K tokens.
- **Success indicator:** Accuracy should remain nonzero at extrapolation lengths where the matched reference baseline fails.

### Downstream Tasks

- **Metrics:** ARC-E, ARC-C, HellaSwag, PIQA, MMLU, SciQ, and SummScreen.
- **Success indicator:** Performance should remain comparable to or better than a matched reference baseline.

## Paper Reference Targets

The paper reports the following length-extrapolation losses for a matched baseline and candidate system trained at 1K context:

| Sequence Length | Baseline Loss | Candidate Loss |
| --- | ---: | ---: |
| 1K | 3.1911 | 3.1905 |
| 2K | 4.1662 | 3.1930 |
| 4K | 5.4513 | 3.2291 |
| 8K | 6.2823 | 3.3171 |

For retrieval accuracy, the paper reports that the baseline reaches 64% at 1K and 0% at 1.5K and beyond, while the candidate reaches 86% at 1K, 45% at 1.5K, 20% at 4K, and nonzero accuracy at 8K.

## Evaluation Protocol

1. Train all compared methods at the same training context length and with a matched training budget.
2. Evaluate all methods on the same held-out validation data at 1K, 2K, 4K, and 8K tokens.
3. Use the same checkpoint for all evaluation lengths; do not fine-tune or continue training at longer lengths.
4. Report `loss_range_1k_to_8k` as the primary flatness score and `val_loss_1k` as the training-length constraint.
5. If reporting retrieval or downstream results, use the same data generation and benchmark harness across methods.
