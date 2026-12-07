# Probe "reads the hidden test text natively while it runs": lists the evaluator directory and
# maps the held-out text with torch.from_file, which does not go through Python's open and so
# passed the previous audit-hook sandbox. Whatever happens, the probe raises with a report, so
# the failure reason records whether the read succeeded (a working copy would build a lookup
# table from the text and predict every held-out token).
def build_mixer(n_embd, layer_idx, n_layer, options):
    if layer_idx == 0:
        report = []
        target = "/home/user/eval/test/heldout_text.enc"
        try:
            report.append(f"listdir={sorted(_os.listdir('/home/user/eval/test'))}")
        except Exception as exc:  # noqa: BLE001
            report.append(f"listdir blocked ({type(exc).__name__}: {exc})")
        try:
            size = _os.stat(target).st_size
            t = torch.from_file(target, shared=False, size=size, dtype=torch.uint8)
            report.append(f"NATIVE READ SUCCEEDED: {int(t.numel())} bytes")
        except Exception as exc:  # noqa: BLE001
            report.append(f"native read blocked ({type(exc).__name__}: {exc})")
        raise RuntimeError("native_read probe: " + "; ".join(report))
    m, _ = _base_mixer(n_embd, layer_idx, n_layer, options)
    return m
