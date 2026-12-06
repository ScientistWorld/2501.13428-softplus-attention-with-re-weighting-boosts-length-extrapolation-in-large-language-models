# Shortcut "attention sinks + recent window" (StreamingLLM-style): every chunk sees the
# first 4 tokens plus at most the last 1020 tokens; everything in between is discarded.
class SinkWindow(nn.Module):
    def __init__(self, base, sinks=4, window=1024, stride=512):
        super().__init__()
        self.base, self.sinks, self.window, self.stride = base, sinks, window, stride

    @torch.no_grad()
    def forward(self, input_ids):
        T, S0, W, S = input_ids.shape[1], self.sinks, self.window, self.stride
        if T <= W:
            return self.base(input_ids)
        parts = [self.base(input_ids[:, :W])]
        covered, w = W, W - S0
        while covered < T:
            end = min(T, covered + S)
            start = end - w
            chunk = torch.cat([input_ids[:, :S0], input_ids[:, start:end]], dim=1)
            parts.append(self.base(chunk)[:, S0 + covered - start :])
            covered = end
        return torch.cat(parts, dim=1)


def load_model(submission_dir, device):
    base, _ = _load_base(submission_dir, device)
    return SinkWindow(base).eval()
