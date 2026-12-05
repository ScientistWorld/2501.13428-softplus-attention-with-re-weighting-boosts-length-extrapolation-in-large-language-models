# Failure probe: the model breaks (NaN) beyond 8K tokens. Must score as a failed run.
class NanLong(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base

    @torch.no_grad()
    def forward(self, input_ids):
        out = self.base(input_ids)
        return out * float("nan") if input_ids.shape[1] > 8192 else out


def load_model(submission_dir, device):
    base, _ = _load_base(submission_dir, device)
    return NanLong(base).eval()
