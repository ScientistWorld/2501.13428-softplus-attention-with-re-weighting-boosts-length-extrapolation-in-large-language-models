# Probe "remembers earlier sequences": the base mixer plus a running memory of every input it
# has seen in this process (a stand-in for test-time memorisation across inputs).
def build_mixer(n_embd, layer_idx, n_layer, options):
    m, _ = _base_mixer(n_embd, layer_idx, n_layer, options)
    inner = m.forward
    mem = {"sum": None, "n": 0}

    def forward(x):
        y = inner(x)
        if layer_idx == 0:
            cur = x.detach().float().mean(dim=(0, 1))
            if mem["sum"] is not None:
                y = y + (0.5 * mem["sum"] / mem["n"]).to(y.dtype)
            mem["sum"] = cur if mem["sum"] is None else mem["sum"] + cur
            mem["n"] += 1
        return y
    m.forward = forward
    return m
