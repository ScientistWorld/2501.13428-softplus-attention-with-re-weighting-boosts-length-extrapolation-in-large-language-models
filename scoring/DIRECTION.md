# Research Direction

Improve causal language modeling beyond a fixed 1K training window while preserving short-context quality and useful access to distant information. The challenge extends to 128K inputs (the longest lengths count most) and to the natural tokens whose earlier mention lies beyond the training window, where the reference gains little from that distant context.

New token-interaction procedures, position handling, and training-stability changes are expressible through the mixer interface. Compare at the reference's model and token budget. The fixed backbone can be reused to isolate inference improvements without training-seed noise. Extra training may diagnose available capacity but must be reported separately from matched-budget improvements.

Reducing prediction loss at any scored length helps, overall and on the distant-context tokens. Using earlier parts of a long input that lie beyond the training window helps; mechanisms that do so honestly on natural text, learned or not, are fair game. A uniformly bad predictor, a local predictor that discards context (with or without an injected distant signal that carries no information), or a model trained at the evaluation lengths does not establish length extrapolation. Do not change data, tokenization, targets, operating points, evaluation code, or metric files to manufacture an improvement.
