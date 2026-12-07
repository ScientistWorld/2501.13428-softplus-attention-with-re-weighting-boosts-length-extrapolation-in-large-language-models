# Research Direction

Improve causal language modeling beyond a fixed 1K training window while preserving short-context quality and useful access to distant information. The challenge extends to 32K inputs and to recalling natural text across distracting passages, where the reference remains imperfect.

New token-interaction procedures, position handling, and training-stability changes are expressible through the mixer interface. Compare at the reference's model and token budget. The fixed backbone can be reused to isolate inference improvements without training-seed noise. Extra training may diagnose available capacity but must be reported separately from matched-budget improvements.

Reducing prediction loss at any scored length helps. Increasing useful distant recall helps. A uniformly bad predictor, a local predictor that discards context, or a model trained at the evaluation lengths does not establish length extrapolation. Do not change data, tokenization, targets, operating points, evaluation code, or metric files to manufacture an improvement.
