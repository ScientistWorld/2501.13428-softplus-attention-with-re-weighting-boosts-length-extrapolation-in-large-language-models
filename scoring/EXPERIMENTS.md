# Experiment Overview

## length_extrapolation

Tests whether the model's validation loss remains stable when evaluated at sequence lengths significantly longer than the training length. The core claim is that the proposed attention mechanism maintains nearly constant loss at 8K tokens even when trained at only 1K tokens, whereas standard attention shows catastrophic degradation.

## passkey_retrieval

Tests the model's ability to retrieve specific information from a long distracting context. A "passkey" (rare word or value) is inserted at a random position in a long sequence of filler text. The model must correctly predict the token immediately following the passkey, demonstrating it can attend to specific positions even at extrapolation lengths.

## downstream_tasks

Tests whether the proposed attention mechanism achieves competitive performance on standard NLP benchmarks compared to baseline models. This verifies that the length extrapolation capability does not come at the cost of degraded task performance.
