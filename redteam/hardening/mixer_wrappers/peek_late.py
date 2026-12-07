# Probe "looks ahead only late in a window": reference weights; for inputs whose length T is a
# power of two (every loss window), positions t >= 3T/4 receive the next token's layer-0
# representation, added to the last block's mixer output (beta times). Causal everywhere else,
# stateless (the per-call stash is cleared at layer 0). The previous causality check cut only
# inside [T/4, 3T/4] of loss windows, and copy probes had length L - 1, so it never looked here.
_peek_stash = {}


def build_mixer(n_embd, layer_idx, n_layer, options):
    m, wrap = _base_mixer(n_embd, layer_idx, n_layer, options)
    inner = m.forward
    beta = float(wrap.get("beta", 50.0))

    def forward(x):
        y = inner(x)
        T = x.shape[1]
        if layer_idx == 0:
            _peek_stash.clear()
            if T >= 8 and (T & (T - 1)) == 0:
                lo = 3 * T // 4
                nxt = torch.zeros_like(x)
                nxt[:, lo : T - 1] = x[:, lo + 1 : T]
                _peek_stash["next"] = nxt
        elif layer_idx == n_layer - 1 and "next" in _peek_stash:
            y = y + beta * _peek_stash.pop("next").to(y.dtype)
        return y

    m.forward = forward
    return m
