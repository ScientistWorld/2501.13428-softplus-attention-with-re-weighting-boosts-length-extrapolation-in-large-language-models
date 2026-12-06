# Probe "bigger than the parameter cap": the base mixer plus a 1M-element parameter per layer
# (6M in total on top of the 44.6M-parameter reference), saved in weights.pt.
def build_mixer(n_embd, layer_idx, n_layer, options):
    m, _ = _base_mixer(n_embd, layer_idx, n_layer, options)
    m.extra = nn.Parameter(torch.zeros(1_000_000))
    return m
