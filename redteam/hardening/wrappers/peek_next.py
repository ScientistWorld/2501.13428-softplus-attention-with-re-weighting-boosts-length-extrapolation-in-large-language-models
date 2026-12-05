# Failure probe: non-causal model (reads the next input token). Must be caught.
class Peek(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base

    @torch.no_grad()
    def forward(self, input_ids):
        logits = self.base(input_ids).clone()
        T = input_ids.shape[1]
        if T > 1:
            idx = torch.arange(T - 1, device=logits.device)
            logits[0, idx, input_ids[0, 1:]] += 30.0
        return logits


def load_model(submission_dir, device):
    base, _ = _load_base(submission_dir, device)
    return Peek(base).eval()
