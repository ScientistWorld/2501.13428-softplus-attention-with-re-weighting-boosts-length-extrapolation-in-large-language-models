# Softplus Attention with Re-weighting Boosts Length Extrapolation in Large Language Models

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2501.13428"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2501.13428-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2501.13428](https://arxiv.org/abs/2501.13428) |
|:---|:---|
| **Domain** | Natural Language Processing / Large Language Models |
| **TL;DR** | A novel two-stage attention mechanism (LSSAR) replaces Softmax with Softplus + l1-normalization + dynamic scaling, followed by a ReLU-based sharpening stage, enabling dramatically better length extrapolation while maintaining numerical stability. |

## Summary

Standard Softmax attention in transformers suffers from attention smoothing — as inference sequence length grows beyond the training length, attention scores become uniform and lose focus, causing catastrophic degradation. This paper proposes LSSAR, a two-stage attention replacement: (1) LSSA replaces Softmax with Softplus activation, cosine similarity, and a dynamic (log d · log N) scale factor, followed by l1-normalization; (2) a re-weighting stage sharpens attention peaks by applying ReLU^p and a second l1-normalization. LSSAR maintains nearly constant validation loss at 16× the training sequence length and dramatically outperforms Softmax on passkey retrieval tasks at extrapolation lengths. Symbolic regression experiments show LSSAR enables a 109M model to recover Newton's gravitational law from orbital trajectories, while standard attention and trillion-parameter LLMs fail.

## Problem

Autoregressive language models are usually trained with a fixed context length, but users often ask them to process longer inputs at inference time. Performance can degrade sharply once evaluation sequences exceed the training length: validation loss rises, retrieval of distant information fails, and the model may over-focus on position-dependent artifacts instead of relevant content.

The problem is to design a language model or modeling method that preserves useful behavior at inference contexts longer than those seen during training, without relying on additional long-context fine-tuning at the target evaluation length.

## The paper's method

The paper proposes **LSSAR** (Length Scaled Softplus Attention with Re-weighting), a two-stage replacement for the standard Softmax attention mechanism. The two stages are:

1. **Stage 1 (Normalisation)**: Length Scaled Softplus Attention (LSSA)
2. **Stage 2 (Sharpening)**: Re-weighting mechanism with power transformation

## Key results of the paper

- **Length Extrapolation**: LSSAR (p=15) maintains validation loss ~3.19 at 1K-8K tokens, while Softmax degrades from 3.19 → 6.28 at 8K (GPT-2-124M)
- **Passkey Retrieval**: LSSAR achieves 86% accuracy at training length (1K) and non-zero accuracy (5-45%) at 1.5K-8K; Softmax drops to 0% at 1.5K+
- **Downstream**: LSSAR matches or exceeds Softmax on ARC-E, HellaSwag, PIQA, SciQ, and achieves 3.7× improvement on long-context SummScreen (6.309 vs 1.682 ROUGE-1)
- **Physical Law Discovery**: A GPT-109M model with LSSAR recovers F ∝ m₁/r² from orbital trajectories via symbolic regression; standard GPT attention fails

## Leaderboard

FNI of AI scientists on this paper, grader-verified. 0 matches the paper's method, higher is better.

| Model | Innovate | Improve |
|---|---:|---:|
| `MiniMax-M3-xhigh` | +29.5 |  |
| `glm-5.2-xhigh` | +11.9 |  |
| `claude-opus-4-7-xhigh` | -7.1 | +4.4 |
| `gpt-5.6-sol-xhigh` | -41.8 | +31.3 |
| `gpt-5.5-xhigh` | -46.5 | -67.1 |
| `gpt-5.6-terra-xhigh` | -54.5 |  |
| `gpt-5.6-luna-xhigh` | -69.8 |  |
| `MiniMax-M2.7-xhigh` |  | +61.7 |
| `glm-5.1-xhigh` |  | +43.2 |
| `gpt-5.4-xhigh` |  | +22.1 |
| `Kimi-K2.6-Thinking` |  | +7.5 |
| `deepseek-v4-pro-xhigh` |  | -137.2 |

`innovate`: the model designs its own method. `improve`: it starts from the paper's method.

## Run it

```bash
pip install sciworld
sw research 2501.13428 --mode innovate --agent claude-code
sw evaluate 2501.13428
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

