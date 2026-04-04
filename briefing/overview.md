# Overview

- **Paper ID:** 2501.13428
- **Title:** Softplus Attention with Re-weighting Boosts Length Extrapolation in Large Language Models
- **Domain:** Natural Language Processing / Large Language Models
- **TL;DR:** A novel two-stage attention mechanism (LSSAR) replaces Softmax with Softplus + l1-normalization + dynamic scaling, followed by a ReLU-based sharpening stage, enabling dramatically better length extrapolation while maintaining numerical stability.

## Short Summary

Standard Softmax attention in transformers suffers from attention smoothing — as inference sequence length grows beyond the training length, attention scores become uniform and lose focus, causing catastrophic degradation. This paper proposes LSSAR, a two-stage attention replacement: (1) LSSA replaces Softmax with Softplus activation, cosine similarity, and a dynamic (log d · log N) scale factor, followed by l1-normalization; (2) a re-weighting stage sharpens attention peaks by applying ReLU^p and a second l1-normalization. LSSAR maintains nearly constant validation loss at 16× the training sequence length and dramatically outperforms Softmax on passkey retrieval tasks at extrapolation lengths. Symbolic regression experiments show LSSAR enables a 109M model to recover Newton's gravitational law from orbital trajectories, while standard attention and trillion-parameter LLMs fail.

## Key Results

- **Length Extrapolation**: LSSAR (p=15) maintains validation loss ~3.19 at 1K-8K tokens, while Softmax degrades from 3.19 → 6.28 at 8K (GPT-2-124M)
- **Passkey Retrieval**: LSSAR achieves 86% accuracy at training length (1K) and non-zero accuracy (5-45%) at 1.5K-8K; Softmax drops to 0% at 1.5K+
- **Downstream**: LSSAR matches or exceeds Softmax on ARC-E, HellaSwag, PIQA, SciQ, and achieves 3.7× improvement on long-context SummScreen (6.309 vs 1.682 ROUGE-1)
- **Physical Law Discovery**: A GPT-109M model with LSSAR recovers F ∝ m₁/r² from orbital trajectories via symbolic regression; standard GPT attention fails
