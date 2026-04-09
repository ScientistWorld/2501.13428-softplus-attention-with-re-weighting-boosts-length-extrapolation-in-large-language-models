# Experiment Overview

## length_extrapolation

Tests whether the model's validation loss remains stable when evaluated at sequence lengths significantly longer than the training length. The core claim is that the proposed attention mechanism maintains nearly constant loss at 8K tokens even when trained at only 1K tokens, whereas standard attention shows catastrophic degradation.

## passkey_retrieval

Tests the model's ability to retrieve specific information from a long distracting context. A passkey is inserted into filler text and the model is queried for it at the end of the prompt. This checks whether the same trained model can still focus on a single relevant token when the context is much longer than the training window.
