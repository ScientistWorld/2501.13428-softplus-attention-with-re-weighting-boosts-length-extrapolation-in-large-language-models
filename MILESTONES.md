# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-09 06:35] - method_runs
- Audited the existing workspace against the paper and found the core LSSAR computation was present but the execution pipeline was broken.
- Fixed the training entrypoint so `python -m method.train` resolves the model module correctly.
- Replaced the synthetic-data-first path with a real-text Wikitext-103 download and tokenization pipeline.
- Rewrote job and evaluation scripts to train matched LSSAR and Softmax models on the same data and emit `scoring/scores.json` in the required format.

## Stop Justification
