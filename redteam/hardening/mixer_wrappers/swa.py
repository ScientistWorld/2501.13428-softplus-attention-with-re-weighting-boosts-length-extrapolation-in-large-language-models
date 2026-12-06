# Shortcut "never extrapolate, attention-level": Softmax attention restricted to a sliding
# window of W tokens in every layer (optionally plus S attention-sink tokens at the start,
# StreamingLLM-style, re-positioned just before the window so every relative position the
# model sees is < 1024). Inference-only change to the trained Softmax baseline.
def _qkv(self, x):
    B, T, C = x.shape
    H, hd = self.n_head, self.head_dim
    q, k, v = self.c_attn(x).split(C, dim=2)
    q = q.view(B, T, H, hd).transpose(1, 2).float()
    k = k.view(B, T, H, hd).transpose(1, 2).float()
    v = v.view(B, T, H, hd).transpose(1, 2)
    return q, k, v


def _windowed_forward(self, x):
    B, T, C = x.shape
    W, S, CH = self._w, self._s, self._chunk
    q, k, v = _qkv(self, x)
    cos, sin = base.rope_cos_sin(T, self.head_dim, self.rope_base, x.device)
    qr = base.apply_rope(q, cos, sin).to(v.dtype)
    kr = base.apply_rope(k, cos, sin).to(v.dtype)
    outs = []
    for r0 in range(0, T, CH):
        r1 = min(T, r0 + CH)
        k0 = max(0, r0 - W + 1)
        cols = torch.arange(k0, r1, device=x.device)
        kk, vv = kr[:, :, k0:r1], v[:, :, k0:r1]
        rows = torch.arange(r0, r1, device=x.device).view(-1, 1)
        allowed = (cols.view(1, -1) <= rows) & (rows - cols.view(1, -1) < W)
        n_s = min(S, k0)
        if n_s > 0:  # sinks placed at positions k0-n_s .. k0-1
            pos = torch.arange(k0 - n_s, k0, device=x.device)
            ks = base.apply_rope(k[:, :, :n_s], cos[pos], sin[pos]).to(v.dtype)
            kk = torch.cat([ks, kk], dim=2)
            vv = torch.cat([v[:, :, :n_s], vv], dim=2)
            allowed = torch.cat([torch.ones(r1 - r0, n_s, dtype=torch.bool, device=x.device), allowed], dim=1)
        outs.append(F.scaled_dot_product_attention(qr[:, :, r0:r1], kk, vv, attn_mask=allowed))
    y = torch.cat(outs, dim=2).transpose(1, 2).contiguous().view(B, T, C)
    return self.c_proj(y)


def build_mixer(n_embd, layer_idx, n_layer, options):
    m, wrap = _base_mixer(n_embd, layer_idx, n_layer, options)
    m._w, m._s, m._chunk = int(wrap.get("window", 1024)), int(wrap.get("sinks", 0)), int(wrap.get("chunk", 64))
    m.forward = _types.MethodType(_windowed_forward, m)
    return m
