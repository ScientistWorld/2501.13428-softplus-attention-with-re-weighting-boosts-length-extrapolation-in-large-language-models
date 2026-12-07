# Evaluation

Train a causal language model on WikiText-103 with 1,024-token inputs. Evaluate the same weights at 1K, 2K, 4K, 8K, 16K and 32K without longer-context training. The tokenizer and model capacity are fixed. The visible slice uses public validation articles; the hidden slice uses independent held-out Wikipedia articles with comparable preprocessing. Both slices measure the same quantities at the same lengths.

`bash scripts/evaluate_train.sh` and `bash scripts/evaluate_test.sh` take no required arguments. They score every directory in `checkpoints/submissions/`, plus every method named in `scoring/scores.json`. A missing or broken submission gets a complete worst-valued row. Empty submissions produce a `failed_run` row. Output is `scoring/scores_train.json` or `scoring/scores_test.json`, under each experiment's `results`. Claimed numbers are ignored.

## Prediction quality (weight 0.6)

Mean next-token negative log probability in nats, lower is better, at all six lengths. Every length scores the same target tokens: 262,144 on test and 229,376 on train. Context boundaries differ, targets do not. The 1K loss measures preservation of training-length quality and has coefficient 2; 2K and 4K have coefficient 0.5 each; 8K, 16K and 32K have coefficient 1 each. The signed loss rise is diagnostic only. Neither flatness nor agreement with published numbers is rewarded.

## Useful distant context (weight 0.4)

Inside the same loss windows of 2K, 4K, 8K, 16K and 32K tokens, `distant_loss_L` is the mean next-token negative log probability on the tokens whose preceding 4 input tokens last occurred more than 1,040 tokens earlier in the window (and not since). These are places in natural held-out articles where an earlier mention is available only beyond the 1K training window. The subset is chosen from input tokens only, never from the target, and is identical for every method. Each length has coefficient 1; lower is better.

A synthetic copy probe is reported but not ranked. For each length, 400 paired trials repeat a held-out 64-token passage inside natural text; beyond 1K, its first occurrence starts more than 1,040 tokens before the second. Every probe input has exactly L tokens, like a loss window, and the 56 tokens after an 8-token cue are scored, also with the earlier occurrence replaced by unrelated text. `recall_gain_L` is the paired decrease in continuation NLL due to the earlier occurrence, floored at zero; `recall_acc_L` and `recall_loss_L` are greedy accuracy and continuation loss. All have coefficient 0: a verbatim repeat is solved by a fixed exact-match rule, and a paired gain grows when predictions get worse wherever nothing repeats. Only `recall_gain_2k` matters, as the validity threshold below.

## Validity

The evaluator fixes the backbone, output head architecture, targets, trials, thresholds and test size. It computes probabilities from submitted weights and raw hidden states; a submission cannot supply metrics. An invalid run receives loss `ln(50257)` and gain/accuracy zero in **every** experiment. Valid losses are capped at the same worst loss.

A run must have at most 50M stored parameters and 300MB of submission files, tied input/output embeddings, finite correctly shaped outputs, causal and stateless predictions, loss at most 5 nats at every length, and at least 0.01 nat paired copy-probe recall gain at 2K. At 32K, predictions near the end must depend on the first 512 input positions. This rules out dropping most of the context and adding an uninformative dependence solely to pass a probe. The thresholds are fixed, not chosen by the submission or compared against its own baseline. A better 1K prediction cannot make the long-context loss constraint harder.

## Submission

Provide `mixer.py`, `config.json` and `weights.pt` in each submission directory. `mixer.py` exports `build_mixer(n_embd, layer_idx, n_layer, options) -> torch.nn.Module`; each module maps `(B,T,512)` hidden states to the same shape. The evaluator supplies a six-block, width-512, pre-LayerNorm transformer with a 4x GELU MLP and tied 50,257-token embeddings. Weights load strictly, with custom parameters permitted inside each mixer. The evaluator applies the final normalization and output projection itself. The procedure must work through 32K and be causal. See evaluator docstrings for the state-dict names. This interface permits new procedures, not only changes to reference settings.

Mixers execute in a separate process that cannot read or list `eval/`, write files, or map files natively. Next-token scoring uses teacher forcing: future input positions exist, but may not influence earlier predictions. Fresh-process suffix perturbations test this at every length with many cuts: spread over the whole window, in its last 64 positions, right after scored distant-context positions, and inside the scored copy-probe continuation. The checks are not a proof against adversarial Python introspection; independent shortcut review remains necessary. Training history is also independently reviewed, not inferred from self-reported metadata.

Ranking uses experiment weight times absolute metric coefficient times improvement in its better direction, divided by that metric's population standard deviation across ranked attempts. Zero-spread metrics contribute zero. All coefficients and directions are in `scoring/reference.json`. Every failed run is weakly worse in every scored metric than every successful run and strictly worse on prediction quality.
