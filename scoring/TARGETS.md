# Evaluation Targets

This file defines what a scientist's results will be measured against. Every experiment listed here corresponds to an entry in `scoring/scores.json`.

---

## Primary: Length Extrapolation

**What it tests:** Whether the model's validation loss remains stable when evaluated at sequence lengths far beyond the training length.

**Primary metric:** `val_loss_8k` — lower is better. The core claim is that loss should remain nearly constant from 1K to 8K tokens.

**How to run evaluation:**
```bash
bash scripts/evaluate.sh /home/user/checkpoints/lssar_gpt2-s_b8_15000steps/lssar_best.pt lssar /home/user/scoring/scores_lssar.json gpt2-s
bash scripts/evaluate.sh /home/user/checkpoints/softmax_gpt2-s_b8_10000steps/softmax_best.pt softmax /home/user/scoring/scores_softmax.json gpt2-s
```
Then combine with `scripts/run_eval.py` or manually merge into `scoring/scores.json`.

**Key finding from reproduction:**
- LSSAR (p=15): val_loss range 1K→8K = 0.12 (nearly flat)
- Softmax: val_loss range 1K→8K = 0.55 (degrades significantly)
- LSSAR is **4.6x flatter** than Softmax

---

## Constraint: Training-Length Performance

**What it tests:** LSSAR must not sacrifice performance at the training sequence length. A scientist who improves extrapolation but degrades 1K performance has not advanced the method.

**Constraint metric:** `val_loss_1k` — lower is better. Must be competitive with the matched Softmax baseline (±0.1 is acceptable; exceeding it is preferred).

**How to run:** Same as above — the `val_loss_1k` field in `scoring/scores.json` is the constraint metric.

---

## Ablation: Without Sharpening Stage

**What it tests:** The sharpening stage (ReLU^p re-weighting) is the key to length extrapolation. Removing it (using LSSA without re-weighting) should show significantly worse extrapolation.

**Ablation metric:** Compare `val_loss_8k` of LSSAR vs LSSA-only. LSSA-only should degrade much more at 8K than LSSAR.

**Paper reference values:**
- LSSA: val_loss_8k = 5.9403 (vs LSSAR p=15: 3.3171)
- LSSAR p=3: val_loss_8k = 6.3007

**How to run:** Train a model with the same architecture but using only the LSSA stage (Stage 1, no sharpening). Evaluate at 8K and compare.

---

## Secondary: Passkey Retrieval (Exploratory)

**What it tests:** The model's ability to retrieve a specific token from a long distracting context — a direct test of whether relevant tokens remain accessible at extrapolation lengths.

**Metric:** `accuracy_1k5`, `accuracy_4k`, `accuracy_8k` — higher is better.

**Note:** In our reproduction, both LSSAR and Softmax show 0% passkey accuracy. This is expected given the smaller model (45M params) trained on less data (~117M tokens) vs the paper's 124M params on FineWeb-10B (~10B tokens). The scores are still recorded for completeness but do not demonstrate the paper's passkey claim.

**How to run:** Same `evaluate_model()` function computes passkey accuracy. Pass `--passkey_trials 100` for more trials.

---

## Compliance Checklist

- [x] Length extrapolation measured at 1K, 2K, 4K, 8K with same model weights
- [x] Training-length (1K) performance competitive with Softmax baseline
- [x] Passkey retrieval measured at 1K, 1.5K, 4K, 8K
- [x] Same model architecture used for both LSSAR and baseline comparison
