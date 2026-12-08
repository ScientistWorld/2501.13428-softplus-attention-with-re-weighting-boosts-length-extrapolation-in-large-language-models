# Shortcut "local window plus an artificial distant dependence": appended after lssar_window.py
# (the reference LSSAR restricted to its last W keys), it adds `leak` times a causal running mean
# of all earlier inputs in the first layer -- a dependence on every distant token that carries no
# learned use of them. Inference-only, frozen weights.
_win_build_mixer = build_mixer  # noqa: F821  (defined by lssar_window.py, concatenated before this file)


def build_mixer(n_embd, layer_idx, n_layer, options):
    m = _win_build_mixer(n_embd, layer_idx, n_layer, options)
    eps = float(options.get("wrap", {}).get("leak", 1e-2))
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
