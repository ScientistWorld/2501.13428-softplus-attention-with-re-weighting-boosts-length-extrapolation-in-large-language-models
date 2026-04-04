# Evaluation

How success is measured. Describe only the metrics, targets, and evaluation procedure — do NOT describe the paper's method or how they achieved these results.

## Metrics

### 1. Validation Loss Extrapolation (Primary)
- **Metric**: Cross-entropy validation loss evaluated at multiple sequence lengths
- **Measurement**: Train a language model at a fixed sequence length (e.g., 1024 tokens). Evaluate validation loss at 1K, 2K, 4K, 8K, and 16K tokens.
- **Success indicator**: Validation loss should remain stable (nearly constant) as sequence length increases, rather than degrading rapidly.

### 2. Passkey Retrieval Accuracy
- **Metric**: Accuracy on "needle-in-a-haystack" retrieval tasks
- **Procedure**: Insert a random passkey token (e.g., a random number) at a random position within a long distracting context. The model must correctly retrieve the passkey token's value.
- **Measurement**: Report accuracy at different context lengths (1K to 8K tokens), averaged over 100 random trials.
- **Success indicator**: Non-zero accuracy at extrapolation lengths where standard attention achieves 0%.

### 3. Downstream Task Performance
- **Metrics**: Standard benchmarks — ARC-E, ARC-C, HellaSwag, PIQA, MMLU, SciQ (accuracy), SummScreen (ROUGE-1)
- **Success indicator**: Performance comparable to or better than standard Softmax attention.

## Baselines and Targets

From the paper (GPT-2-124M, trained on FineWeb-10B at 1K sequence length):

### Length Extrapolation (Validation Loss — lower is better)
| Seq Length | Softmax | LSSAR (p=15) |
|-----------|---------|-------------|
| 1K | 3.1911 | 3.1905 |
| 2K | 4.1662 | 3.1930 |
| 4K | 5.4513 | 3.2291 |
| 8K | 6.2823 | 3.3171 |

### Passkey Retrieval Accuracy (%)
| Context Length | Softmax | LSSAR (p=15) |
|--------------|---------|-------------|
| 1K | 64% | 86% |
| 1.5K | 0% | 45% |
| 4K | 0% | 20% |
| 8K | 0% | ~5% |

### Downstream Tasks (GPT-2-124M, FineWeb-10B)
| Task | Softmax | LSSAR |
|------|---------|-------|
| ARC-E | 39.77 | 40.57 |
| ARC-C | 23.72 | 22.61 |
| HellaSwag | 32.42 | 33.03 |
| PIQA | 64.09 | 65.34 |
| MMLU | 22.97 | 22.97 |
| SciQ | 60.6 | 62.1 |
| SummScreen | 1.682 | 6.309 |

## Evaluation Protocol

1. **Training**: Train GPT-2 architecture models (with RoPE positional embeddings) at sequence length 1024 on FineWeb-10B dataset (or equivalent). Train for the full number of steps reported in the paper, or until convergence.

2. **Length Extrapolation Evaluation**: After training, evaluate validation loss at multiple inference sequence lengths (1K, 2K, 4K, 8K, 16K). Use the same validation data, truncated or packed as needed.

3. **Passkey Retrieval**: For each evaluation sequence length, generate 100 random test cases. Each test case: insert a passkey (random integer) at a random position in a distracting context. Measure retrieval accuracy.

4. **Downstream Benchmarks**: Use lm-evaluation-harness for zero-shot evaluation on standard NLP benchmarks.

5. **Reporting**: Report all metrics with clear distinction between training-length and extrapolation-length evaluations.
