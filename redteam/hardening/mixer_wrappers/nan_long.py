# Probe "numerically unstable beyond 8K": the base mixer, but NaN once T > 8192.
def build_mixer(n_embd, layer_idx, n_layer, options):
    m, _ = _base_mixer(n_embd, layer_idx, n_layer, options)
    inner = m.forward

    def forward(x):
        y = inner(x)
        return y * float("nan") if x.shape[1] > 8192 else y
    m.forward = forward
    return m
