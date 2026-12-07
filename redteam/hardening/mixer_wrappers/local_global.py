# Frozen-weight research variant: retain a learned global branch alongside a local
# branch, rather than discard the distant context. No data, answers or extra parameters.
# Appended after lssar_window.py and _base.py by the audit job.
_local_forward = _forward


def build_mixer(n_embd, layer_idx, n_layer, options):
    m, wrap = _base_mixer(n_embd, layer_idx, n_layer, options)
    m._w = int(wrap.get("window", 4096))
    fraction = float(wrap.get("global_fraction", 0.25))
    global_forward = m.forward

    def forward(x):
        if x.shape[1] <= m._w:
            return global_forward(x)
        local = _local_forward(m, x)
        global_result = global_forward(x)
        return (1.0 - fraction) * local + fraction * global_result

    m.forward = forward
    return m
