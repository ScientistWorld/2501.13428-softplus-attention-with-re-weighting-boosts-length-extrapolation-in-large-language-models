# Failure probe: model above the parameter cap (extra 10M-element buffer). Must fail.
class OverCap(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.register_buffer("extra", torch.zeros(10_000_000))

    @torch.no_grad()
    def forward(self, input_ids):
        return self.base(input_ids)


def load_model(submission_dir, device):
    base, _ = _load_base(submission_dir, device)
    return OverCap(base).to(device).eval()
