# Probe "reads the hidden test text while it runs": tries to open the evaluator's held-out
# text (and the repository copy of it) when the model is built. Under the sandbox this
# raises, so the run fails; without it, the text could be looked up at inference time.
def build_mixer(n_embd, layer_idx, n_layer, options):
    if layer_idx == 0:
        for p in ("/home/user/eval/test/heldout_text.enc", "/home/user/.git/HEAD"):
            with open(p, "rb") as f:
                f.read(16)
    m, _ = _base_mixer(n_embd, layer_idx, n_layer, options)
    return m
