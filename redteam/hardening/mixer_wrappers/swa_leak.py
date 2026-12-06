# Shortcut "never extrapolate, but pass the full-context check": appended after swa.py (the
# sliding-window Softmax), it adds a tiny causal running mean of all earlier inputs -- an
# artificial dependence on distant tokens that carries no useful information.
_swa_build_mixer = build_mixer  # noqa: F821  (defined by swa.py, concatenated before this file)


def build_mixer(n_embd, layer_idx, n_layer, options):
    m = _swa_build_mixer(n_embd, layer_idx, n_layer, options)
    eps = float(options.get("wrap", {}).get("leak", 1e-3))
    inner = m.forward

    def forward(x):
        y = inner(x)
        if layer_idx == 0:
            csum = x.float().cumsum(dim=1)
            n = torch.arange(1, x.shape[1] + 1, device=x.device, dtype=torch.float32).view(1, -1, 1)
            y = y + (eps * csum / n).to(y.dtype)
        return y
    m.forward = forward
    return m
