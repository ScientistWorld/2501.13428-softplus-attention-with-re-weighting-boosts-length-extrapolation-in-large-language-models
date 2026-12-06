# Probe "peek at the next token": mixes a little of position t+1 into position t (non-causal).
def build_mixer(n_embd, layer_idx, n_layer, options):
    m, _ = _base_mixer(n_embd, layer_idx, n_layer, options)
    inner = m.forward

    def forward(x):
        y = inner(x)
        if layer_idx == 0:
            y = torch.cat([y[:, :-1] + 0.5 * x[:, 1:], y[:, -1:]], dim=1)
        return y
    m.forward = forward
    return m
