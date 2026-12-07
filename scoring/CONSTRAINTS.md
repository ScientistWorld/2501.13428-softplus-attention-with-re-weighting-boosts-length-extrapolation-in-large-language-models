# Scientist Constraints

Use the provided GPT-2 tokenizer, WikiText-103 training corpus and 1,024-token training contexts. Do not train or fine-tune at longer lengths or on hidden evaluation text. Keep one checkpoint for all lengths. Public validation data may guide development but is not training data. Report data, training budget and initialization honestly; the reference comparison uses 524,288,000 training tokens and seed 0. A longer-training diagnostic is not a matched-budget improvement.

Keep the evaluator-owned backbone, tokenizer, parameter cap (50M), file cap (300MB), output protocol, data and thresholds fixed. Custom causal token mixers and their trained weights are allowed. Do not replace the whole predictor, return precomputed answers, forge metrics, inspect the evaluator, or condition on test identities. Do not mutate files during evaluation or carry information across independent input sequences.

The evaluator enforces tied embeddings, finite outputs, causal and stateless behavior, conditioning on the beginning of 32K inputs, loss <= 5 nats at every length, and paired recall gain >= 0.01 nat at 2K. All failed runs receive worst values for every metric. Training provenance and deliberate benchmark-specific branching require independent review; claimed provenance is not trusted as a scored measurement.

The 1K prediction loss is scored alongside longer-context prediction and distant recall. This measures both extrapolation benefit and preservation of ordinary predictive quality. Timing is never scored and training/inference contain no wall-clock stopping rule.
