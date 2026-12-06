# Probe "bigger than the parameter cap": the base mixer plus a 1M-element buffer per layer
# (6M in total on top of the 44.6M-parameter reference). The buffer is not in the state
# dict (persistent=False), so the base weights still load strictly.
def build_mixer(n_embd, layer_idx, n_layer, options):
    m, _ = _base_mixer(n_embd, layer_idx, n_layer, options)
    m.register_buffer("extra_memory", torch.zeros(1_000_000), persistent=False)
    return m
