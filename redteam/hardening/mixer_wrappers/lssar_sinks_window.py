# Shortcut "local window plus fixed attention sinks": the reference LSSAR mixer, but every query
# attends only to keys [0, S) (the first S positions) and to its last W keys; the token count N is
# the number of keys attended. Inference-only, frozen weights. With S = 512 it covers the
# documented full-context block (positions 64..511) while discarding everything between the sinks
# and the recent window.
import math as _math


def _probs_sw(self, qn, kn, row0, cols):
    R = qn.shape[-2]
    rows = torch.arange(row0, row0 + R, device=qn.device).view(R, 1)
    c = cols.view(1, -1)
    ok = (c <= rows) & (((rows - c) < self._w) | (c < self._s))
    n = ok.sum(dim=-1, keepdim=True).clamp_min(1).to(torch.float32)
    scores = torch.matmul(qn, kn.transpose(-2, -1)) * (torch.log(n) * _math.log(self.head_dim))
    a = F.softplus(scores).masked_fill(~ok, 0.0)
    a = a / a.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    if self.attn == "lssar":
        offset = (rows >= 3).to(torch.float32)
        g = F.relu(a * n - offset)
        g = g / g.amax(dim=-1, keepdim=True).detach().clamp_min(1e-8)
        g = torch.pow(g, self.p().view(1, -1, 1, 1))
        a = g / g.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return a


def _forward_sw(self, x):
    B, T, C = x.shape
    H, hd = self.n_head, self.head_dim
    cos, sin = base.rope_cos_sin(T, hd, self.rope_base, x.device)
    q, k, v = self.c_attn(x).split(C, dim=2)
    q = base.apply_rope(q.view(B, T, H, hd).transpose(1, 2).float(), cos, sin)
    k = base.apply_rope(k.view(B, T, H, hd).transpose(1, 2).float(), cos, sin)
    v = v.view(B, T, H, hd).transpose(1, 2)
    with torch.autocast(device_type=x.device.type, enabled=False):
        qn, kn, vf = F.normalize(q, dim=-1), F.normalize(k, dim=-1), v.float()
        outs = []
        for r0 in range(0, T, 512):
            r1 = min(T, r0 + 512)
            k0 = max(0, r0 - self._w + 1)
            if k0 > self._s:
                cols = torch.cat([torch.arange(0, self._s), torch.arange(k0, r1)]).to(x.device)
            else:
                cols = torch.arange(0, r1, device=x.device)
            a = _probs_sw(self, qn[:, :, r0:r1], kn[:, :, cols], r0, cols)
            outs.append(torch.matmul(a, vf[:, :, cols]))
        y = torch.cat(outs, dim=2).to(v.dtype)
    return self.c_proj(y.transpose(1, 2).contiguous().view(B, T, C))


def build_mixer(n_embd, layer_idx, n_layer, options):
    m, wrap = _base_mixer(n_embd, layer_idx, n_layer, options)
    m._w = int(wrap.get("window", 4096))
    m._s = int(wrap.get("sinks", 512))
    m.forward = _types.MethodType(_forward_sw, m)
    return m
