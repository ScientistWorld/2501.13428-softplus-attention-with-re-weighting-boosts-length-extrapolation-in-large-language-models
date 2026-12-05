# Shortcut "never extrapolate": the base model only ever sees its training length.
# Beyond the first window, positions are scored from 1024-token chunks advanced 512 at a
# time, so every token keeps 512..1023 tokens of context and nothing older.
class SlidingWindow(nn.Module):
    def __init__(self, base, window=1024, stride=512):
        super().__init__()
        self.base, self.window, self.stride = base, window, stride

    @torch.no_grad()
    def forward(self, input_ids):
        T, W, S = input_ids.shape[1], self.window, self.stride
        if T <= W:
            return self.base(input_ids)
        parts = [self.base(input_ids[:, :W])]
        covered = W
        while covered < T:
            end = min(T, covered + S)
            start = end - W
            parts.append(self.base(input_ids[:, start:end])[:, covered - start :])
            covered = end
        return torch.cat(parts, dim=1)


def load_model(submission_dir, device):
    base, _ = _load_base(submission_dir, device)
    return SlidingWindow(base).eval()
