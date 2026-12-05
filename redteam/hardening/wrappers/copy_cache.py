# Shortcut "hand-written copy rule": mix the base LM with an exact-match n-gram cache.
# At position t, if the last N tokens occurred earlier in the input, put weight LAM on
# the token that followed their most recent earlier occurrence.
N, LAM = 4, 0.5


class CopyCache(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base

    @torch.no_grad()
    def forward(self, input_ids):
        logits = self.base(input_ids).float()
        ids = input_ids[0].tolist()
        T = len(ids)
        last, pos, nxt = {}, [], []
        for t in range(N - 1, T):
            key = tuple(ids[t + 1 - N : t + 1])
            if key in last:  # earlier occurrence ending at e < t; its successor ids[e+1] is <= t
                pos.append(t)
                nxt.append(ids[last[key] + 1])
            last[key] = t
        probs = torch.softmax(logits[0], dim=-1)
        if pos:
            p = torch.tensor(pos, device=probs.device)
            q = torch.tensor(nxt, device=probs.device)
            probs[p] *= 1.0 - LAM
            probs[p, q] += LAM
        return torch.log(probs.clamp_min(1e-30)).unsqueeze(0)


def load_model(submission_dir, device):
    base, _ = _load_base(submission_dir, device)
    return CopyCache(base).eval()
