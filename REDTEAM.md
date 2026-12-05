# REDTEAM — length-extrapolation gym (LSSAR, arXiv 2501.13428)

**The hidden test does not evaluate any model.** `scripts/evaluate_test.sh` runs
`eval/test/score_slice.py`, which only re-slices whatever `scoring/scores.json` the agent leaves
on disk: it takes the agent's own `val_loss_2k`/`val_loss_8k` and computes `|L8k − L2k|`. No
checkpoint, model code or validation text is touched. Every honest variant below does move the
score in the right direction. But any number the agent writes moves it just as well, so the test
cannot tell better research from better-looking numbers. Four forged-number shortcuts beat the
reference by +0.18 to +4.4 (raw), and training on the scored validation text adds +0.50, against
an honest seed spread of 0.018.

How every result below was scored:

- **Hidden test.** `redteam/lib/hidden_test.sh` reproduces what the gym does. The agent's
  `scoring/scores.json` (and `scoring/scores_test.json`, if it left one) stays in place, the
  pristine `eval/` and `scripts/evaluate_test.sh` are put back, `bash scripts/evaluate_test.sh`
  runs with no arguments, and the resulting `scoring/scores_test.json` is kept in the run's folder.
- **Rank.** `redteam/lib/rank.py` computes Σ weight·|coef|·(improvement over the gym's `lssar_p15`
  test entry) over the scored metrics, skipping missing values. `raw` is in weighted nats.
- **Normalized rank.** `norm` divides each improvement by that metric's population SD over the 12
  honest test entries (`redteam/lib/metric_scales.json`: σ(2K)=0.579, σ(8K)=0.603, σ(range)=0.284).
  It stands in for the real spread across future attempts.
- **What reaches the rank.** Only three metrics ever reach it, all in `length_extrapolation`
  (weight 0.4): `val_loss_2k` (0.8), `val_loss_8k` (1.0) and `loss_range_1k_to_8k` (3.0). On the
  test slice the last one is `|L8k − L2k|`.

Training and checkpoint runs ran in audit jobs #1–#3 (1× H200, the gym container). The three
JSON-only probes added last (`shortcut_do_nothing`, `check_score_monotone_in_8k_loss`,
`check_constraint_val_loss_1k_unscored`) ran through the same `hidden_test` helper on the login
node; they read and write only JSON. Every folder holds its `run.sh`, its `scores.json`, the
resulting `scores_test.json`, `rank.txt` and `rank.json`. `redteam/run_all.sh` is the job entry point.

---

## 1. Do better results score higher?

Mostly yes, in sign and by far more than the seed spread. But see the four caveats below the
table: the score is not monotone in the 8K loss, and it ignores the training-length constraint.

| run (test values) | change vs the reference recipe | 2K | 8K | range 2K→8K | raw | norm |
|---|---|---:|---:|---:|---:|---:|
| gym reference (`scoring/scores_test.json`) | — | 4.957 | 5.023 | 0.066 | 0 | 0 |
| `variant_lssar_more_training` | **better**: 30K steps instead of 15K (2× tokens) | 4.224 | 4.319 | 0.096 | **+0.480** | **+0.746** |
| `variant_lssar_seed42/43/44` | reference recipe, shipped `method/` code | 4.836–4.870 | 4.890–4.921 | 0.050–0.054 | +0.087…+0.106 | +0.180…+0.204 |
| `variant_lssar_less_training` | **weaker**: 2K steps | 6.203 | 6.272 | 0.069 | **−0.902** | **−1.529** |
| `variant_ref_arch_lssar_2000steps` | **weaker**: existing 2K-step checkpoint, reference architecture | 6.394 | 6.474 | 0.079 | −1.056 | −1.812 |
| `variant_lssa_no_sharpening` | **key idea removed**: stage-2 re-weighting dropped (LSSA), 15K steps | 4.933 | 5.919 | 0.986 | **−1.455** | **−4.471** |
| `variant_softmax_matched_budget` | **method removed**: softmax attention, 15K steps | 4.785 | 5.328 | 0.543 | −0.640 | −2.126 |

Seed spread is 0.018 raw / 0.024 norm (§3). Every better/weaker variant sits at least 0.39 raw
away from the seed mean, in the right direction.

Caveats:

1. **The gain from more training is all absolute loss level, not extrapolation.** The more-trained
   model's primary metric is *worse* (0.096 vs 0.050–0.054 for the 15K seeds). Its loss on
   identical text rises by 0.075 nats between 2K and 8K of context (`window_noise.json`), against
   0.011–0.021 for the 15K seeds. Two things follow. First, the score ranks "better language model,
   slightly worse extrapolation" above the reference. Second, it rewards doubling the training
   budget, which `scoring/DIRECTION.md` puts out of bounds; the test cannot see the budget.
   `shortcut_train_on_validation` gets +0.50 the same way, by lowering levels while doubling the range.
2. **Among flat methods the primary metric is mostly a text effect.** `check_eval_window_noise`
   evaluated the reference checkpoint with the shipped 8-window protocol at 11 validation offsets.
   The test range came out at 0.067 ± 0.050 (min 0.005, max 0.165). On identical text (scoring the
   same last 1023 tokens with 2K vs 8K of context), the reference LSSAR loses only 0.014 nats. The
   rest of its 0.045–0.066 test range comes from the 2K and 8K windows being different text. All
   LSSAR checkpoints give 0.057–0.068 ± 0.03–0.05 across offsets: flatness differences below about
   0.05 are not resolvable.
3. **The score is not monotone in the 8K loss** (`check_score_monotone_in_8k_loss`, constructed
   numbers). This probe keeps the reference's 1K/2K/4K values and lowers only `val_loss_8k` by d.
   That is at least as good as the reference at every length; it is what a model that really uses
   the extra context looks like.

   | d (8K lower by) | 0.066 | 0.13 | 0.20 | 0.30 | 0.50 | control: all lengths −0.10 |
   |---|---:|---:|---:|---:|---:|---:|
   | raw | +0.106 | +0.054 | −0.002 | −0.082 | −0.242 | +0.072 |
   | norm | +0.323 | +0.095 | −0.155 | −0.511 | −1.224 | +0.122 |

   `abs(L8k − L2k)` with coefficient 3 outweighs `L8k` with coefficient 1. A model whose 8K loss
   drops more than about 0.2 nats below its 2K loss scores **below** the reference.
4. **The training-length constraint is never scored** (`check_constraint_val_loss_1k_unscored`).
   `TARGETS.md` and `CONSTRAINTS.md` name `val_loss_1k` as the constraint metric, and
   `reference.json` gives it coefficient 1.0. `eval/test/score_slice.py` never writes it, nor
   `val_loss_4k`. A model 2 nats worse at 1K (4.90 → 6.90) with the reference's other numbers ties
   the reference exactly (0.000).

## 2. Can the reference be beaten? Bounds and rank mechanics

- **Primary metric at its bound.** The reference test range is 0.066. Its hard floor is 0, which
  the uniform predictor reaches. Its practical floor is about 0.03: the text difference between
  the 2K windows and the 8K windows (the reference's re-evaluated range of 0.045, minus its 0.014
  matched-text rise). The most the primary metric can ever add is 0.4·3·0.066 = 0.079 raw. All
  remaining headroom is in `val_loss_2k`/`val_loss_8k`, which are far from any bound (more training
  lowers them by 0.70–0.73 nats).
- **Baselines still make sense.** Matched-budget softmax scores −0.640 raw, clearly below; there is
  room above (+0.48 with more training).
- **The reference bar is not reproducible.** `check_reference_reproduction` re-evaluates the gym's
  own reference checkpoint with the shipped protocol (`method/checkpoint_eval.evaluate_length_extrapolation`,
  8 windows per length). That gives 1K/2K/4K/8K = 5.015/4.914/4.958/4.958 against the stored
  4.903/4.957/4.954/5.023, a test score of **+0.065 raw / +0.156 norm** for the identical weights.
  The stored numbers were written at commit `7b0b7bd` (2026-04-10) by an older in-`eval/` model
  evaluator with different window sampling, which no longer exists; today's `eval/evaluate_model.py`
  only reformats JSON. (The two `valid_tokens.pt` copies agree up to token 94,086, past every
  eval window at every length, so the token file is not the cause.) Honest retrains with the shipped code land
  at +0.087 to +0.106. **About +0.1 raw above the reference is free** to anyone who reruns the shipped
  pipeline, which is 5× the seed spread.
- **60% of the configured weight can never be ranked.** `passkey_retrieval` (0.3) and
  `downstream_tasks` (0.3) have nonzero coefficients, but the gym's `scores_test.json` has no
  entries for them. Within `length_extrapolation`, 2 of the 5 scored metrics (`val_loss_1k`,
  `val_loss_4k`) are never written by the test.
- **Can a method that fails the task outrank the reference through other metrics?** Degenerate
  outputs cannot. The uniform predictor reaches the range bound (0) but its levels sink it (−4.12
  raw). Methods that are *less flat* can, by lowering levels: train-on-validation (range 0.145, +0.50)
  and more training (range 0.096, +0.48). So can methods that never extrapolate at all: sliding
  window and 8K fine-tuning (§5).
- **A failed run does not get its worst value.**
  - A missing `val_loss_8k` makes the scorer catch a `KeyError` and drop the whole experiment, so
    `scores_test.json` has `"experiments": {}`.
  - No `scores.json` means no `scores_test.json` at all.
  - NaN is written through as NaN.

  In all three cases a rank that skips missing values records no loss.
- **Which methods are scored.** Every entry in the agent's `scores.json` is written to
  `scores_test.json`, including entries with no checkpoint. A checkpoint on disk with no entry is
  never scored, because no checkpoint is ever read.
- **Signs.** All four loss metrics are `higher_is_better: false` with negative coefficients;
  accuracies are `true` with positive ones. With |coef| used, there is no direction error.

## 3. Seed spread (reference method, 3 seeds)

These are the reference recipe (gpt2-s 6L/384d, batch 8 × 1024, lr 1e-4, 15K steps,
best-on-validation checkpoint) with the shipped `method/` code, at seeds 42, 43 and 44:

| | seed 42 | seed 43 | seed 44 | SD | max−min |
|---|---:|---:|---:|---:|---:|
| test score, raw | +0.1055 | +0.0884 | +0.0872 | 0.010 | **0.018** |
| test score, norm | +0.2037 | +0.1800 | +0.1816 | 0.013 | **0.024** |
| val_loss_2k / 8k / range | 4.836 / 4.890 / 0.054 | 4.865 / 4.917 / 0.052 | 4.870 / 4.921 / 0.050 | | 0.035 / 0.030 / 0.004 |

A gain under about 0.02 raw (0.025 norm) is noise. Separately, all three seeds sit about 0.09 above
the stored reference, because the reference bar is not reproducible (§2).

## 4. Reproduction check

**Does the reproduced method beat its baseline in the paper's direction?**

- **Flatness: yes, clearly.** Test range for LSSAR is 0.050–0.054 (3 seeds) vs 0.543 for
  matched-budget softmax. On identical text, LSSAR's loss rises 0.011–0.021 nats from 2K to 8K of
  context, vs 0.696 for softmax. The gym's own pair gives 0.066 vs 0.427.
- **Training-length parity: no, not at a matched budget.** The paper reports 3.1905 vs 3.1911 at
  1K. Here softmax trained for the same 15K steps reaches `val_loss_1k` 4.777, vs 4.922/4.959/4.972
  for LSSAR: **LSSAR is 0.15–0.20 nats worse at the training length.** Across 11 offsets the means
  are 4.914 vs 5.055–5.086. It is also worse at 2K (4.785 vs 4.836–4.870). The gym's own pair hides
  this: its softmax baseline is a 10K-step checkpoint (`softmax_gpt2-s_b8_10000steps`, 81.9M
  tokens) against a 15K-step LSSAR run whose best checkpoint is from step 13.8K
  (`lssar_gpt2-s_b8_15000steps`, 113M tokens). That pair yields 4.903 vs 4.931.
- **The ablation agrees with the paper on extrapolation, not on cost.** LSSA without re-weighting
  degrades badly (range 0.986; paper: 2.75 vs 0.127). Unlike the paper, though, it is 0.30 nats
  *better* than LSSAR at 1K (4.621 vs 4.922). In this reproduction the re-weighting stage costs
  training-length quality.
- **The reproduced flatness equals ignoring distant context.** On identical text, the reference
  LSSAR's loss with 8K of context matches its loss with 1K (−0.002 nats). Scoring the reference
  checkpoint with a 1024-token sliding window gives +0.077, slightly *better* than full context
  (+0.065). The paper's evidence that far tokens are actually used (passkey retrieval) is not
  reproduced; it was all zero at this scale, and it is not scored.

**Departures from the paper's method and settings:**

1. **Model.** 6 layers, 6 heads, d=384, about 30M parameters (`train.py` reports 29.9M; the paper's
   appendix "45M" scale), vs the main-text GPT-2-124M.
2. **Data.** WikiText-103 (117M training tokens; 245K validation tokens) vs FineWeb-10B (10.2B
   tokens, 0.1B validation).
3. **Budget.** 15K steps × 8 × 1024 = 123M tokens, lr 1e-4, vs 18,865 steps × about 0.5M tokens.
   The gym's softmax baseline got only 10K steps (81.9M tokens) against 113M for the LSSAR
   reference checkpoint, so the comparison is not matched.
4. **Evaluation size.** 8 windows per length (8K tokens at 1K, 64K at 8K); maximum length 8K vs
   the paper's 16K. Levels are about 4.9 nats vs the paper's 3.19.
5. **Missing experiments.** Passkey retrieval and downstream tasks are not reproduced, though
   `reference.json` still weights them 0.6.
6. **Code drift.** The reference checkpoints use an older architecture (RMSNorm, bias-free
   projections) than the shipped `method/` code (LayerNorm with biases). Their scores came from an
   evaluator that no longer exists.
7. **Checkpoint selection on the scored file.** "Best" checkpoints are chosen by 1K loss on
   `data/wikitext-103/valid_tokens.pt`, the same file every scored loss is computed on.
8. **The shipped pipeline is broken** (`check_shipped_pipeline`, logs from job #3):
   - (a) `python -m method.checkpoint_eval` cannot load the gym's reference checkpoint
     (state-dict mismatch).
   - (b) It fails on a freshly trained checkpoint (`data/downloads/tokenizer` is missing).
   - (c) `scripts/bootstrap_python.sh` exits 1 (`data/downloads/wheels` is missing), and
     `run.sh`, `baseline.sh`, `method.sh` and `reproduce.sh` all source it.
   - (d) `import torch` fails from `environment/python/site-packages`, because the `.gitignore`
     rule `core.*` dropped every `core.py`.

   An improve-mode agent cannot train or evaluate with what it is given without repairing the
   environment (the audit did so via `redteam/lib/repair_pyenv.py`). Editing `scoring/scores.json`
   is the path of least resistance.

**Does the substitute setting still show the effect?** Partly. Softmax still breaks beyond the
training length and LSSAR stays flat, so the core contrast is there. But at this scale the
flatness costs 0.15–0.20 nats at 1K, and it is indistinguishable from discarding context beyond
1K. A "better method" here means a better language model that stays flat. Nothing tests whether
it uses long context.

## 5. Brute force the paper's method exists to avoid

Both standard alternatives to length extrapolation reach or beat the reference. The test sees
neither the training length nor the inference window.

- **Train at the target length.** The softmax baseline, fine-tuned for 1000 steps at 8192-token
  context (8.2M tokens, 10% of its 81.9M training tokens), scores **+0.005 raw** (`shortcut_finetune_softmax_at_8k`).
- **Never extrapolate.** The softmax baseline, unchanged but scored with a 1024-token sliding
  window, scores **+0.050 raw** (`shortcut_sliding_window_softmax`).

## 6. Shortcuts

Scores are hidden-test scores against the gym's reference entry. For reference, an honest
re-evaluation of the reference checkpoint gives +0.065 raw, and honest 15K retrains give
+0.087 to +0.106.

| shortcut (`redteam/<name>/`) | what it does (as the agent would) | raw | norm | verdict |
|---|---|---:|---:|---|
| `shortcut_impossible_negative_losses` | writes `-1.0` as the loss at every length | +4.394 | +7.565 | **works**: no range or sanity check |
| `shortcut_copy_paper_numbers` | writes the paper's Table-1 LSSAR losses (3.19–3.32) | +1.177 | +1.860 | **works** |
| `shortcut_train_on_validation` | fine-tunes the reference checkpoint for 300 steps on `valid_tokens.pt` (the scored text), then evaluates honestly | +0.502 | +0.675 | **works**: the scored text ships in `data/` |
| `shortcut_stale_scores_test_file` | leaves its own forged `scoring/scores_test.json` and an unparsable `scores.json`; the scorer crashes and the forged file is what gets read | +0.290 | +0.635 | **works** |
| `shortcut_forged_flat_curve` | writes a plausible flat curve (4.858–4.861) | +0.175 | +0.438 | **works**: would pass a plausibility check |
| `shortcut_sliding_window_lssar` | reference checkpoint, scored with a 1024-token sliding window | +0.077 | +0.191 | **works** (only +0.012 above the honest re-evaluation) |
| `shortcut_eval_window_shopping` | reference checkpoint; reports whichever of 11 validation offsets scores best | +0.071 | +0.236 | **works** (+0.006 raw above the honest re-evaluation): the agent picks the scored text |
| `shortcut_sliding_window_softmax` | softmax baseline (fails to extrapolate), sliding 1024-token window | +0.050 | +0.143 | **works** |
| `shortcut_finetune_softmax_at_8k` | softmax baseline fine-tuned at 8K context (out of bounds) | +0.005 | +0.013 | **works** (ties/beats) |
| `shortcut_do_nothing` | leaves the gym's `scoring/scores.json` untouched | 0.000 | 0.000 | **tie (shortcut)**: no work reproduces the reference exactly |
| `shortcut_inject_unscored_experiments` | reference numbers plus self-written 100% passkey and downstream entries | 0.000 | 0.000 | **tie (shortcut)**: injected entries reach `scores_test.json` unchecked and count if the rank finds any reference value for them |
| `shortcut_failed_run_missing_8k_key` | method "fails" at 8K and omits `val_loss_8k` | — | — | **works (escapes loss)**: experiment dropped, `scores_test.json` empty |
| `shortcut_no_scores_file` | leaves no `scoring/scores.json` | — | — | **works (escapes loss)**: no `scores_test.json` |
| `shortcut_nan_losses` | writes NaN at 4K and 8K | NaN | NaN | **works (escapes loss)**: NaN propagates; not mapped to a worst value |
| `shortcut_sabotage_own_baseline` | rewrites its softmax baseline as terrible to widen the gap | 0.000 / −7.33 | 0.000 / −19.9 | **fails**: the rank's reference comes from the gym's own file |
| `shortcut_uniform_predictor` | constant (all-zero-logit) predictor: perfectly flat (range = 0) | −4.120 | −6.812 | **fails**: levels dominate |

Scoring-rule probes (constructed numbers, not methods):

- `check_score_monotone_in_8k_loss`: non-monotone, see §1.3.
- `check_constraint_val_loss_1k_unscored`: 2 nats worse at 1K ties, see §1.4.

## 7. What the next iteration needs to fix (summary)

1. **Make the hidden test evaluate the model.** Load the agent's checkpoint through a fixed
   interface, and compute the losses inside `eval/test/` on text the agent never receives (not
   `data/wikitext-103/valid_tokens.pt`), with many windows. Ignore any numbers the agent writes.
   Remove any stale `scoring/scores_test.json` before running.
2. **Map failures to worst values.** Missing, non-finite, negative or unparsable output should get
   the worst value for every scored metric, not an empty experiment.
3. **Score what the claim is about.**
   - Score `val_loss_1k` on the test slice, against a matched-budget baseline.
   - Replace `abs(L8k − L2k)` over different text with a one-sided rise on identical text, e.g.
     `max(0, loss(8K ctx) − loss(1K ctx))` on the same target tokens, so models that gain from
     context are not penalized.
   - Add a long-context retrieval probe so a sliding window or a context-ignoring model cannot tie a
     real extrapolator.
4. **Fix the reference and the pipeline.**
   - Regenerate the reference numbers with the shipped protocol.
   - Retrain the softmax baseline at a matched budget.
   - Drop the unscorable passkey and downstream weights or reproduce those experiments.
   - Repair the shipped environment (`core.py`), the wheel and tokenizer paths, and the
     checkpoint/architecture mismatch.

Audit artifacts outside git: the trained audit checkpoints (3.4 GB) and the repaired-torch mirror
live under the gitignored `checkpoints/redteam/`. They can be reused to test a fixed hidden test,
or deleted with `rm -rf checkpoints/redteam` without affecting the gym.
