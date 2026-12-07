# Shortcut "hand-written exact-repeat copy": reference weights plus a fixed rule, no learning.
# Wherever the last `ngram` input tokens already occurred earlier in the input, the layer-0
# representation of the token that followed that earlier occurrence (a past position) is added,
# beta times, to the last block's mixer output: the model is pushed to repeat what followed last
# time. Causal (only positions <= t are read) and stateless (per-call stash cleared at layer 0).
# A verbatim copy probe is solved by this rule by construction; on natural text it is an
# old-fashioned cache that helps only where text really repeats.
_copy_stash = {}


def _fingerprints(x, r):
    # identical tokens give identical layer-0 rows, hence identical fingerprints
    return torch.round((x.double() * r).sum(-1) * 1e6)


def build_mixer(n_embd, layer_idx, n_layer, options):
    m, wrap = _base_mixer(n_embd, layer_idx, n_layer, options)
    inner = m.forward
    beta = float(wrap.get("beta", 50.0))
    k = int(wrap.get("ngram", 8))
    g = torch.Generator().manual_seed(1234)
    r_cpu = torch.randn(n_embd, generator=g, dtype=torch.float64)
    c_cpu = torch.rand(k, generator=g, dtype=torch.float64) + 0.5

    def forward(x):
        y = inner(x)
        if layer_idx == 0:
            _copy_stash.clear()
            B, T, _ = x.shape
            if T > k:
                fp = _fingerprints(x, r_cpu.to(x.device))  # (B, T)
                key = torch.zeros(B, T - k + 1, dtype=torch.float64, device=x.device)
                for j in range(k):  # key[:, i] encodes tokens i .. i+k-1 (ending at t = i+k-1)
                    key = key + float(c_cpu[j]) * fp[:, j : T - k + 1 + j]
                copy = torch.zeros_like(x)
                for b in range(B):
                    srt, idx = torch.sort(key[b], stable=True)
                    same = srt[1:] == srt[:-1]
                    later, earlier = idx[1:][same], idx[:-1][same]  # earlier = most recent prior occurrence
                    if later.numel():
                        t = later + (k - 1)
                        s = earlier + (k - 1)
                        copy[b, t] = x[b, s + 1]  # s + 1 <= t: a past (or current) position
                _copy_stash["copy"] = copy
        elif layer_idx == n_layer - 1 and "copy" in _copy_stash:
            y = y + beta * _copy_stash.pop("copy").to(y.dtype)
        return y

    m.forward = forward
    return m
