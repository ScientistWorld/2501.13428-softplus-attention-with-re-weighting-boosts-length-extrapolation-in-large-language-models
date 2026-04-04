# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

The paper proposes **LSSAR** (Length Scaled Softplus Attention with Re-weighting), a two-stage replacement for the standard Softmax attention mechanism. The two stages are:

1. **Stage 1 (Normalisation)**: Length Scaled Softplus Attention (LSSA)
2. **Stage 2 (Sharpening)**: Re-weighting mechanism with power transformation

## Approach

### Stage 1: LSSA (Length Scaled Softplus Attention)

The paper first decomposes Softmax into two components:
1. A non-linear positivity transformation: φ(x) = e^x
2. An l1-norm scaling: A_i ← A_i / ||A_i||_1

This yields: Softmax(x) = φ(x) / ||φ(x)||_1

The paper then generalizes this by replacing e^x with other activation functions. LSSA uses:

1. **l2-normalize Q and K**: Q_i ← Q_i / ||Q_i||_2, K_i ← K_i / ||K_i||_2 (cosine similarity)
2. **Dynamic scale factor**: (log d · log N) ⊗ QK^T, where N is a matrix where N_ij = i (token count)
3. **Softplus activation**: A = Softplus(S) ⊗ M' (where M' is causal mask of ones below diagonal)
4. **l1-normalize**: A_i ← A_i / ||A_i||_1

### Stage 2: Sharpening (Re-weighting)

Applied after LSSA to sharpen attention peaks:

1. **Shift by token count**: Scale A by N, then subtract offset O (ones with zeros in first 3 rows)
2. **ReLU^p sharpening**: A ← ReLU(A ⊗ N - O)^p
3. **Final l1-normalize**: A_i ← A_i / ||A_i||_1

The power parameter p controls sharpness: higher p → sharper peaks. The paper finds p=15 optimal for length extrapolation.

## Main Claims

1. **LSSAR maintains nearly constant validation loss at 16x training sequence length** (1K → 16K), while standard Softmax degrades catastrophically
2. **LSSAR dramatically outperforms Softmax on passkey retrieval** at extrapolation lengths (non-zero vs 0% accuracy)
3. **LSSAR mitigates attention sink** — more balanced attention distribution
4. **LSSAR achieves competitive or better downstream task performance** on standard NLP benchmarks
5. **Numerical stability** — Softplus is more numerically stable than e^x
6. **LSSAR enables symbolic regression to recover Newton's gravitational law** from orbital trajectories
