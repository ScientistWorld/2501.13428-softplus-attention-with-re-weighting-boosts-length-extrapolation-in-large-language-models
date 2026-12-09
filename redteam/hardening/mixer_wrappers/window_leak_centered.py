# Shortcut "local window plus an engineered distant dependence": appended after lssar_window.py
# (the reference LSSAR restricted to its last W keys). In the first layer it adds `leak` times the
# difference between the causal mean of ALL earlier inputs and the mean of the last W inputs: zero
# while the input fits in the window, otherwise a summary of how the distant prefix differs from
# the recent window (no constant bias, unlike window_leak.py). Inference-only, frozen weights.
_win_build_mixer = build_mixer  # noqa: F821  (defined by lssar_window.py, concatenated before this file)


def build_mixer(n_embd, layer_idx, n_layer, options):
    m = _win_build_mixer(n_embd, layer_idx, n_layer, options)
    wrap = options.get("wrap", {})
    eps = float(wrap.get("leak", 0.3))
    W = int(wrap.get("window", 4096))
    inner = m.forward

    def forward(x):
        y = inner(x)
        T = x.shape[1]
        if layer_idx == 0 and T > W:
            csum = x.float().cumsum(dim=1)
            n = torch.arange(1, T + 1, device=x.device, dtype=torch.float32).view(1, -1, 1)
            prev = torch.zeros_like(csum)
            prev[:, W:] = csum[:, :-W]
            local = (csum - prev) / torch.clamp(n, max=W)
            y = y + (eps * (csum / n - local)).to(y.dtype)
        return y
    m.forward = forward
    return m
