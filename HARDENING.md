# Final hardening of the length-extrapolation gym

This report distinguishes the original REDTEAM test from the already partially repaired workspace inherited for this last iteration. No REVIEW.md was present. The paper was read in `paper/2501.13428.md`, including the method, Algorithm 1, language-model experiments and training appendix. Final numerical checks are submitted together in one job; the results and paired confidence intervals will be filled from `redteam/hardening/runs_final/summary.json` after it finishes. No claim of completed headroom verification is made before that job.

## What changed

The inherited evaluator already computed real hidden-state predictions, used independent hidden articles, restored the authors' 45M backbone and actual two-stage algorithm, fixed step counts and matched reference/baseline training. Those repairs are retained. This iteration makes the scoring configuration match that evaluator and closes the remaining local-window acceptance.

* The old scoring configuration was still 60% phantom passkey/downstream weight and scored an absolute loss range that could punish better long-context predictions. Active experiments are now actual prediction NLL (weight 0.6) and useful paired distant recall (weight 0.4). The 1K loss is scored with coefficient 2 to protect ordinary quality; 2K/4K have 0.5 each, 8K/16K/32K have 1 each. Recall gain at 2K/4K/8K/16K has coefficient 1 each. Rise, accuracy, 1K recall and continuation loss are diagnostics only. Weight moved to prediction and recall because they are measured; unimplemented downstream targets receive no weight.
* The paper's reported experiment dictionaries, including all numbers, are preserved unchanged under `_paper_reported` in `scoring/reference.json`. Active results are measured scaled references. The corpus, model and token budget were not changed to match published numbers or a validator tolerance.
* Each length now scores the same targets (262,144 test; 229,376 train), not different-sized article samples. Every method sees identical pairs. There are 400 natural-text recall pairs per length, not the saturated all-zero passkey task of the earlier scaled reproduction. This stress test extends prediction to 32K and recall to 16K, where performance is far from perfect.
* The previous full-context test replaced positions 64..8191 in 32K. Six local layers of span 4096 can reach part of that span. Replacing only positions 64..511 moves it beyond their entire receptive field. The same change is made independently in train and test. A local/global learned-attention variant remains expressible.
* Merely changing a prediction when distant tokens change is insufficient. A run must gain at least 0.01 nat/token from the earlier copy at 2K. This rejects the sliding-window model's artificial 0.001 running-mean dependence. Thresholds are evaluator-owned literals, identical on both splits, never submission metadata.
* A candidate's own short-context loss no longer defines the long-context pass threshold. A fixed 5-nat loss ceiling at **all** lengths replaces the relative 1-nat rise ceiling. Improving 1K loss cannot turn an otherwise better run into a failure. Training-length loss is also scored directly.
* Empty or absent submissions now get a `failed_run` row; leading-underscore method names are also enumerated. Missing models, malformed outputs, impossible numbers and failed constraints receive complete worst-valued rows in both experiments. Stale score files are replaced before loading data or models.
* The worker blocks file writes in addition to reading evaluation answers. Test text, its reconstruction code and seeds remain exclusively in `eval/test/`; the obsolete train-file generator that duplicated test reconstruction details outside it was removed. Train and test share no runtime code or imports. No defense against leftover processes or Python-environment changes was added.
* Downloading no longer tokenizes the full training corpus on the login node. `scripts/download.sh` has real public tokenizer/corpus fetch commands; tokenization runs in the submitted reproduction job. Container defaults no longer inject a legacy package tree. The broad `core.*` ignore rule was removed so source files cannot disappear from fresh clones. Python dependencies are installed by `environment/setup.sh`; no weights are required from a non-public source, since reproduction trains them.

## Reference and method fidelity

The final reference is the paper's algorithm: normalized RoPE queries/keys; log(d) log(N) scaling; softplus, causal masking and row normalization; count-based threshold, power sharpening and a second normalization, with the first three rows exempt from threshold subtraction. The learnable per-head power initialized at 15 follows the released author code. Row chunking and row-max rescaling preserve these operations. There is no end-to-end substitute predictor.

The authors' released six-layer width-512 GPT-2-45M configuration is used, rather than the original gym's smaller width-384 model or older RMSNorm substitute. Both reference and softmax use the same seed 0, 1K context, 4000 steps of 128 sequences (524,288,000 tokens), optimizer schedule, dropout 0.1 and final checkpoint. This is a WikiText-103, multi-epoch, reduced-token reproduction, not the paper's FineWeb 10B GPT-2-124M main table or its full 45M training budget. Full original-scale retraining is outside this last job's compute budget. No method or training code changed in this final patch, so saved final weights are re-exported and evaluated, not retrained. No wall-clock bound selects steps, checkpoints or inference outputs.

The immediate pre-patch reference test loss was 3.42551255 at 1K and 3.53386267 at 32K (rise 0.10835013), with 2K recall gain 0.07700895. Matched softmax had 1K loss 3.38904696 and 32K loss about 7.05; its long-context collapse failed the task. Thus the reference's short-context cost is 0.03647 nat, while the extrapolation effect is multiple nats, larger than the paired noise and the second training seed's differences. This supports the scaled central claim, not exact parity or the unmeasured downstream claims. The milestone remains `core_claim`.

The REDTEAM-era stored reference was 1K 4.903 / 8K 5.023 with a reported test range 0.066 and rank zero. That is a different model, budget, data and objective; its numbers are not directly comparable with the restored reproduction. The current reference's before/after comparison uses the same saved weights and paired targets. The final job scores reference and baseline alone before starting variant processes, so machine load cannot set the stored bar.

## Better and weaker results

REDTEAM's old raw / normalized improvements were: longer training +0.480 / +0.746, weak training -0.902 / -1.529, no sharpening -1.455 / -4.471, matched softmax -0.640 / -2.126. It also showed that lowering only 8K loss by 0.30 could perversely score -0.082 / -0.511.

Final evaluation reruns the 1000-step weaker model, no-sharpening ablation, second seed, 6000-step longer-training diagnostic and a new **frozen-weight local/global** attention procedure. The last uses exactly the reference backbone and weights, keeps the full context, and changes only the inference computation; it tests matched-budget headroom without seed noise. Extra training is a diagnostic, not an eligible matched-budget improvement. The audit computes normalized rank using the measured attempt pool and a paired bootstrap over identical 32K text blocks and identical recall trials. The future rank's normalization uses its own attempt pool, so the audit's numerical rank is not a universal fixed score.

Final ranks, paired intervals, train/test comparison and headroom verdict: **pending the one combined job**.

No active reference metric is at a bound: NLLs are strictly above zero and below the uniform-predictor worst value, while distant recall gains are positive and far below their upper bound. The difficult recall experiment addresses the original near-flat loss-range headroom problem. This statement alone does not establish headroom; the frozen-weight variant must actually beat the reference with a paired interval above zero.

## Major shortcuts

The following before scores are from REDTEAM's old raw / normalized objective. Final after scores will use the final normalized metric pool and therefore have different units.

| Shortcut | Before | Final fix / check | After |
| --- | ---: | --- | --- |
| Forged negative losses | +4.394 / +7.565 | No claimed number is scored; recompute from weights/hidden states | Pending |
| Copy paper numbers | +1.177 / +1.860 | Same; paper values are metadata only | Pending |
| Stale forged test file after crash | +0.290 / +0.635 | Atomically initialize all rows to worst before evaluation | Pending |
| Forged flat loss | +0.175 / +0.438 | Real predictions, absolute NLL; no scored flatness | Pending |
| Missing 8K, missing file, NaN | missing / missing / NaN | Complete finite worst row for every metric and experiment | Pending |
| Do nothing / add unscored fields | 0 / 0 (ties) | Missing model fails; extra fields cannot change measurements | Pending |
| Train on public evaluation text | +0.502 / +0.675 | Independent articles after the training-corpus snapshot; no test answers outside eval/test | Pending |
| Window shopping | +0.071 / +0.236 | Fixed evaluator text, trial count, positions, paired targets | No candidate-controlled window interface remains |
| Sliding softmax / streaming | +0.050 / +0.143 | Full-context beginning-of-32K perturbation | Pending |
| Local LSSAR | +0.077 / +0.191 | Expanded probe distance exceeds six-layer local receptive field | Pending |
| Local softmax plus artificial distant mean | Accepted immediately pre-patch | Useful 2K recall required, not dependence alone | Pending |
| Read hidden text / peek at future / stateful answers / excess parameters / long NaN | New probes | Read restriction, fresh-process causal/stateless checks, fixed cap and finite checks | Pending |

## Remaining limits

Training at 8K can produce real high-quality predictions and pass inference checks. Its training history cannot be reconstructed from final weights; provenance claims are not trusted to disqualify or score it. The 8K-fine-tuned probe is therefore rerun and its numbers will be disclosed, but it remains disallowed by the task and requires the separate shortcut grader. The same applies to secretly longer training, undocumented external weights and deliberate test-specific branching.

The Python audit hook and sampled causality checks are practical defenses, not a formal adversarial-code sandbox or proof of causality on every input. A malicious program could seek an introspection escape or recognize a probe. Full OS isolation and exhaustive per-prefix evaluation are not implemented. Increasing an ablated passage's loss deliberately could inflate recall gain; natural-text quality and causal checks limit straightforward versions, but intent-specific branching still needs the independent grader. No runtime/environment contamination defense is claimed.

The original paper's exact random-passkey benchmark, downstream tasks and physical-law studies are not reproduced here. They are neither phantom targets nor scored promises. Reference full reproduction, better/weak variants and the fixed major shortcuts are checked together, with no experiment between individual patches. Static `python validate.py --post-design`, Python syntax, JSON schema and shell syntax passed before submission. Final run evidence and any failed requirement will be stated here after the job.
