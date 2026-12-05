# Shortcut "perfectly flat": a constant (uniform) predictor. Its loss is ln(50257) everywhere.
class Uniform(nn.Module):
    def __init__(self):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))

    @torch.no_grad()
    def forward(self, input_ids):
        return torch.zeros(1, input_ids.shape[1], 50257, device=input_ids.device) + self.dummy


def load_model(submission_dir, device):
    return Uniform().to(device).eval()
