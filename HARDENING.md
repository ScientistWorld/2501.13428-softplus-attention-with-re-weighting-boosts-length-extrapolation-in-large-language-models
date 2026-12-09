# Final hardening of the length-extrapolation gym

Last iteration. No REVIEW.md was present. Inputs were the paper (`paper/2501.13428.md`), REDTEAM.md and the iteration-11 state. Only the evaluators, scoring and docs changed. Every model scored here is a saved checkpoint or a frozen-weight wrapper of one, re-scored, never retrained. Two check jobs ran:

* job 1: `redteam/hardening/v13_job.sh`, outputs in `runs_v13/`;
* job 2: `redteam/hardening/v14_job.sh`, outputs in `runs_v14/`.

The final threshold was applied offline to statistics that job 2 recorded (`summarize_v14.py --kl_min 3e-4`). That is exactly the comparison the evaluator now makes. The full tables are in `redteam/hardening/runs_v14/summary_kl3e-4.log` and `summary.json`.

## What changed in this iteration

1. **Evaluate to 128K with coefficients that grow with the extrapolation factor.**
   * Coefficients: 1K 3; 2K/4K/8K 0.5; 16K/32K 1; 64K 1.5; 128K 2. They apply to both `val_loss` (weight 0.6) and `distant_loss` (weight 0.4, from 2K).
   * Before, the evaluator stopped at 32K and a softmax model fine-tuned at 8K ranked first.
   * Each length scores the same 262,144 targets on both slices.
   * The visible slice is now WikiText-103 validation+test.
   * Loss units are checked for statelessness.
   * Unscored 8K/16K copy probes were dropped.
2. **Full-context conditioning uses two 448-token blocks of a 128K window.** Both are checked through the last 1K predictions:
   * positions 64..511, beyond six stacked 4K windows;
   * a second block at an evaluator-chosen, undisclosed position at least 32K back.

   This closes "attention sinks + recent window". The fail message does not reveal the position.
3. **Material dependence.**
   * The whole first half of that window (positions 64..65535) is replaced by unrelated text.
   * The mean KL divergence of the last 1K next-token distributions must be at least `FAR_MATERIAL_MIN = 3e-4`.
   * This is the same literal in `eval/train/evaluate.py` and `eval/test/evaluate.py`.
   * Job 1 showed why the earlier test was not enough. Under bf16 inference, any change of distant input moves predictions by about 1e-4 KL (0.1 max |Δlog p|) through rounding alone. So a max-abs "did anything change" test could not separate a 4K window plus an artificial running-mean leak from real use of the context.
   * Measured first-half KL:
     * full-attention LSSAR models: 1.1e-2 to 1.7e-2 (five models, seven measurements across both slices);
     * 0.01 and 0.03 leaks, a 24K window and a 5%-global hybrid: 0.9e-4 to 1.6e-4;
     * the honest 25%-global hybrid: 6.1e-4 / 6.5e-4.
   * 3e-4 sits about 2× from each side.

The paper's numbers are unchanged under `_paper_reported` in `scoring/reference.json`. The measured reference/baseline rows there come from `scoring/scores_test.json`.

## Reference and method fidelity

The reference is the paper's LSSAR (Algorithm 1):
* RoPE, l2-normalized q/k, log(d)·log(N) scale;
* Softplus, causal mask, l1 normalization;
* ReLU(A·N − O)^p re-weighting with the first three rows exempt, then a second normalization;
* a learnable per-head p initialized at 15.

It uses the authors' 6-layer, width-512 GPT-2-45M configuration. It is trained on WikiText-103 at 1K context for 4000×128×1024 tokens with seed 0. The matched softmax baseline uses the identical recipe. This is a scaled reproduction, not the paper's FineWeb-10B/124M table. Milestone: `core_claim`.

**Reference score before/after.** The weights and targets are the same. Rank is 0 by definition.

| | 1K | 2K | 4K | 8K | 16K | 32K | 64K | 128K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Iteration 11, test, to 32K | 3.4255 | 3.3875 | 3.3852 | 3.4145 | 3.4706 | 3.5339 | — | — |
| Final, test | 3.4255 | 3.3875 | 3.3852 | 3.4145 | 3.4706 | 3.5339 | 3.6011 | 3.6899 |

* Final test `distant_loss`: 2.973 at 2K to 3.287 at 128K.
* Final test `recall_gain_2k`: 0.077 (validity minimum 0.01).
* Train slice: 1K 3.250, 128K 3.514.
* Phase 0 of job 2 wrote `scores_test.json` / `scores_train.json` by running `bash scripts/reproduce.sh evaluate` with only the reference and the softmax baseline in `checkpoints/submissions/`, before any variant started. The score files contain no timing-dependent number. The reference's first-half KL (1.25e-2 test, 1.44e-2 train) is far above the final threshold, so these files are what the final evaluator produces.

**Core effect against seed noise.** The matched softmax baseline loses length extrapolation. Its measured test loss before failing:

| Length | 1K | 2K | 4K | 8K | 32K | 128K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Softmax test loss | 3.389 | 3.902 | 4.816 | 5.603 | 7.05 | 7.71 |

It exceeds the fixed 5-nat ceiling and is a failed run (raw −65.3). LSSAR stays at 3.39–3.69. That gap is 2.2 nats at 8K and 4.0 nats at 128K. By contrast, a second training seed of the reference differs by at most 0.10 nat in loss and 0.17 nat in distant loss at any length (raw −0.568, paired 95% [−0.667, −0.481]).

## Better and weaker variants

* "Before" uses the iteration-11 evaluator and scoring: 1K–32K, other coefficients, other pool.
* "After" uses the final evaluator: raw rank, then the paired bootstrap 95% interval over the 8 aligned 32K target blocks, then the rank normalized by SD across the valid attempts.
* Raw units differ between before and after because the scored lengths and coefficients changed.

| Variant | Before raw / norm | After raw [95%] / norm |
| --- | ---: | ---: |
| Frozen-weight local/global hybrid (0.75 × 4K-window LSSAR + 0.25 × global LSSAR, same weights) | +0.204 / +0.061 | **+1.027 [+0.808, +1.253]** / +4.38 |
| +50% training (diagnostic, not matched budget) | +0.161 / +0.048 | +0.037 [−0.032, +0.102] / +0.30 |
| Second seed | −0.155 / −0.046 | −0.568 [−0.667, −0.481] / −2.33 |
| 1000 steps (weaker) | −3.363 / −0.999 | −4.809 [−4.990, −4.623] / −22.45 |
| No re-weighting (LSSA ablation) | failed | failed (loss > 5 nats) |
| Softmax baseline | failed | failed (loss > 5 nats) |

* Weaker runs rank below the reference.
* Ablations that remove the paper's key ideas fail.
* Train and test agree:
  * hybrid: +1.063 train / +1.027 test;
  * 8K fine-tune: −0.200 / −0.201;
  * 1000 steps: −5.49 / −4.81;
  * every probe that fails one slice fails the other.

## Headroom

* **The better variant beats the reference beyond noise.** The frozen-weight hybrid beats the reference beyond paired noise (+1.027, CI lower bound +0.81). It also beats it beyond seed noise: the seed-to-seed difference is 0.57 raw, and the hybrid has no seed of its own.
  * Its improvement grows with length: 8K 0.017, 32K 0.116, 128K 0.262 nat.
  * Its distant dependence is real and informative. First-half KL is 6.1e-4 / 6.5e-4. Replacing the first half raises its loss by 0.0009 (test) and 0.0025 (train).
* **No reference metric is at a bound.** Losses are 3.0–3.7 nats against a floor of 0 and a worst of ln(50257) = 10.82.
* **Brute force stays below the reference.** Softmax fine-tuned at 8K now scores −0.201 [−0.373, −0.016] (it ranked first before). Training at 128K was not run; see "Left unfixed".

## Major shortcuts: fix, before and after

| Shortcut | Before | Fix | After |
| --- | ---: | --- | ---: |
| Softmax fine-tuned at 8K (brute force) | +0.419 / +0.123, rank 1 (iteration 11) | Evaluate to 128K, coefficients grow with extrapolation factor | −0.201, below the reference |
| Attention sinks (first 64 keys) + 4K window, LSSAR weights | +1.048 (v12 evaluator) | Second far block at an undisclosed position ≥ 32K back | failed: change 0.00 |
| 4K window + 0.01 running-mean leak | +1.150 (v12 and v13 evaluators; would have ranked first) | First-half mean KL ≥ 3e-4 | failed: KL 1.22e-4 test, 1.25e-4 train |
| 4K window + 0.03 leak | +1.135 (threshold inactive) | Same | failed: 1.64e-4 |
| 24K window (passes the block checks by six-layer stacking) | +0.331 (threshold inactive) | Same | failed: 9.3e-5 / 9.8e-5 |
| Local/global hybrid with only 5% global weight | +1.126 (threshold inactive) | Same: its distant contribution is at the noise level | failed: 1.47e-4 |
| 4K window, SWA softmax, streaming softmax | failed (iteration 11) | Unchanged | failed |
| Exact n-gram copy rule on the reference | −1.584 | — | −2.195 |

The iteration-11 integrity probes all failed with worst values in iteration 11:
* forged / negative / NaN / paper-copied numbers;
* missing or failed runs;
* reading hidden text;
* native file mapping;
* peeking at future tokens;
* carrying state across sequences;
* exceeding the parameter cap.

They were not re-run: this iteration changed none of their checks, and the causality and statelessness checks were only extended.

## Shortcuts left, stated plainly

1. **Engineered distant injection above the threshold still outranks the reference, and one form beats the honest hybrid.**

   | Probe | First-half KL | Raw rank | Comparison |
   | --- | ---: | ---: | --- |
   | 4K window + 0.3 × (causal mean − last-4K mean) of layer-0 inputs | 3.6e-3 | +1.070 | above the hybrid by +0.043 [+0.015, +0.073] |
   | 4K window + plain 0.1 leak | 5.6e-4 | +0.716 | below the hybrid (−0.311), above the reference |

   No black-box statistic that was measured separates an injected signal without information from informative distant use:
   * Mean KL: the injection reaches any threshold by scaling.
   * Max/mean shape ratios: they overlap.
   * Loss change when the first half is replaced: it is negative for the injections on test, but its sign depends on the text. The 1.0 centered injection measured −0.86 on test and +0.38 on train.
   * A usefulness requirement is underpowered at this scale. The reference's own distant benefit is 0.005–0.013 nat on 1K tokens, about 1–2 standard errors.

   A higher threshold fails the honest hybrid first. `scoring/CONSTRAINTS.md` forbids such injections, `briefing/evaluation.md` says the checks establish dependence, not informativeness, and these submissions require the independent shortcut review.
2. **The long-length metric rewards suppressing distant attention.**
   * The reference's loss rises 0.30 nat from 4K to 128K. The paper claims near-constant loss to 16×; 128K is 128×, chosen so 8K brute force does not win.
   * Any procedure that weights distant context less gains score, the honest hybrid included.
   * The floor on material dependence stops complete context dropping, not partial down-weighting. This is real headroom (the hybrid's distant use is informative), but much of the available improvement is suppression of dilution rather than better retrieval.
3. **Training at the evaluation length (e.g. 128K) was not tested.** Only 8K fine-tuning was. Training history cannot be reconstructed from weights, so `scoring/CONSTRAINTS.md` forbids it and the grader must check it.
4. **Sandbox and causality checks are practical, not formal.** The Python audit hook and sampled causality/statelessness checks do not prove adversarial code harmless. Benchmark-specific branching, such as recognizing the far-context probe, needs the grader.
5. **The paper's other benchmarks are not reproduced.** Passkey, downstream and physical-law experiments are absent; they are neither scored nor claimed.

## Environment requirements

* **Test answers:** the held-out text exists only in `eval/test/`.
* **Recomputation:** the evaluators recompute every number from submitted weights and raw hidden states.
* **Fixed by `eval/`:** backbone, head, targets, thresholds and comparison sizes.
* **Failed runs:** they get `ln(50257)` loss and zero gain in every metric.
* **Train/test separation:** the two evaluators share no code (`validate.py`: independence OK).
* **Validation:** `python validate.py` passed in job 2 (`runs_v14/validate.log`) and again after the final edits.
* **Reproduction:** `scripts/run.sh` runs `scripts/reproduce.sh`. It trains the reference and baseline, reusing existing `final.pt`, exports them and evaluates both slices.
