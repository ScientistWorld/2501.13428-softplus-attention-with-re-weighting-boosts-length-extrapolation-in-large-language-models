#!/usr/bin/env python3
"""Model worker for eval/train/evaluate.py: the only process in which submission code runs.

Protocol (driven by the parent, one request at a time):
  stdin  line 1   {"submission_dir", "device", "workspace"}
  stdin  line k   {"ids": [...], "rows": [lo, hi]}       one input sequence (token ids)
  fd N   replies  header line {"ok", ...,"nbytes"} + raw float32 payload
The worker returns only the final residual stream h (rows lo..hi-1, before the final
LayerNorm) of the fixed backbone with the submission's mixer in every block. The parent
applies the submission's (fixed-architecture) final LayerNorm and
tied LM head to h itself and computes every number from it. Nothing the submission writes
or prints is read except h. This file holds no data and no keys.

Before the submission's code is imported, an audit hook blocks reading or listing the
evaluator's directory and the repository database, opening directories outside the
submission, subprocesses, ctypes, and file-system changes; the evaluator's directory is
dropped from sys.path; and torch's native file readers (``from_file``, which bypass
Python's open) are disabled.
"""

from __future__ import annotations

import json
import os
import sys
import traceback

N_LAYER, N_EMBD, MLP_MULT, VOCAB = 6, 512, 4, 50257


def build_fixed_model(build_mixer, options: dict):
    import torch.nn as nn
    import torch.nn.functional as F

    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.c_fc = nn.Linear(N_EMBD, MLP_MULT * N_EMBD)
            self.c_proj = nn.Linear(MLP_MULT * N_EMBD, N_EMBD)

        def forward(self, x):
            return self.c_proj(F.gelu(self.c_fc(x), approximate="tanh"))

    class Block(nn.Module):
        def __init__(self, i: int):
            super().__init__()
            self.ln_1 = nn.LayerNorm(N_EMBD)
            self.attn = build_mixer(N_EMBD, i, N_LAYER, dict(options))
            if not isinstance(self.attn, nn.Module):
                raise RuntimeError("build_mixer must return a torch.nn.Module")
            self.ln_2 = nn.LayerNorm(N_EMBD)
            self.mlp = MLP()

        def forward(self, x):
            h = self.ln_1(x)
            y = self.attn(h)
            if not hasattr(y, "shape") or tuple(y.shape) != tuple(h.shape):
                raise RuntimeError(f"mixer returned {getattr(y, 'shape', type(y).__name__)} for input {tuple(h.shape)}")
            x = x + y
            return x + self.mlp(self.ln_2(x))

    class FixedGPT(nn.Module):
        def __init__(self):
            super().__init__()
            self.wte = nn.Embedding(VOCAB, N_EMBD)
            self.h = nn.ModuleList([Block(i) for i in range(N_LAYER)])
            self.ln_f = nn.LayerNorm(N_EMBD)  # applied by the parent, not here
            self.lm_head = nn.Linear(N_EMBD, VOCAB, bias=False)
            self.lm_head.weight = self.wte.weight

        def residual(self, idx):
            x = self.wte(idx)
            for block in self.h:
                x = block(x)
            return x

    return FixedGPT()


def install_sandbox(workspace: str, sub_dir: str) -> None:
    ws = os.path.realpath(workspace)
    deny = [os.path.join(ws, "eval"), os.path.join(ws, ".git")]
    sub = os.path.realpath(sub_dir)
    pid = str(os.getpid())
    blocked = {"subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork", "os.forkpty",
               "pty.spawn", "ctypes.dlopen", "ctypes.dlsym", "ctypes.call_function", "os.chmod", "os.chown",
               "os.rename", "os.remove", "os.rmdir", "os.link", "os.symlink", "os.truncate", "os.utime",
               "shutil.copyfile", "shutil.move", "shutil.rmtree", "socket.connect", "socket.bind"}

    def under(p: str, root: str) -> bool:
        return p == root or p.startswith(root + os.sep)

    def hook(event, args):
        if event in ("os.listdir", "os.scandir", "glob.glob"):
            path = args[0] if args else None
            if path is not None and not isinstance(path, int):
                p = os.path.realpath(os.fsdecode(path) if not isinstance(path, str) else path)
                if any(under(p, d) for d in deny):
                    raise PermissionError(f"gym sandbox: {p} cannot be listed by a submission")
        elif event == "open":
            path = args[0]
            if isinstance(path, int) or path is None:
                return
            mode, flags = args[1], args[2]
            if (isinstance(mode, str) and any(c in mode for c in "wax+")) or \
                    (isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)):
                raise PermissionError("gym sandbox: submission file writes are not allowed")
            p = os.path.realpath(os.fsdecode(path))
            if any(under(p, d) for d in deny):
                raise PermissionError(f"gym sandbox: {p} is not readable by a submission")
            if os.path.isdir(p) and not under(p, sub):
                raise PermissionError(f"gym sandbox: directory {p} cannot be opened by a submission")
            if p.startswith("/proc/") and not (p.startswith("/proc/self") or p.startswith("/proc/thread-self")
                                               or p.startswith(f"/proc/{pid}/")):
                raise PermissionError(f"gym sandbox: {p} is not readable by a submission")
        elif event in blocked:
            raise PermissionError(f"gym sandbox: '{event}' is not allowed in a submission")
        elif event == "import":
            fn = args[1] if len(args) > 1 else None
            if fn and under(os.path.realpath(os.fsdecode(fn)), sub) and not str(fn).endswith(".py"):
                raise PermissionError(f"gym sandbox: compiled module {fn} cannot be imported by a submission")

    sys.addaudithook(hook)
    sys.path[:] = [p for p in sys.path if not any(under(os.path.realpath(p or "."), d) for d in deny)]


def block_native_file_readers(torch) -> None:
    """torch.from_file / Storage.from_file read files natively, past the audit hook."""
    def denied(*args, **kwargs):
        raise PermissionError("gym sandbox: native file reads (from_file) are not allowed in a submission")

    owners = [torch, getattr(torch._C, "_VariableFunctions", None)]
    for mod, names in ((torch, [n for n in dir(torch) if n.endswith("Storage")]), (torch.storage, dir(torch.storage))):
        for n in names:
            try:
                obj = getattr(mod, n)
            except Exception:  # noqa: BLE001
                continue
            if isinstance(obj, type):
                owners.append(obj)
    for owner in owners:
        if owner is None or not hasattr(owner, "from_file"):
            continue
        try:
            setattr(owner, "from_file", staticmethod(denied) if isinstance(owner, type) else denied)
        except (AttributeError, TypeError):
            pass
    try:
        torch.ops.aten.from_file = denied
    except Exception:  # noqa: BLE001
        pass


def main() -> None:
    sys.dont_write_bytecode = True
    out = os.fdopen(int(sys.argv[1]), "wb", buffering=0)
    _write = out.write
    _dumps = json.dumps
    _readline = sys.stdin.readline
    _loads = json.loads

    def send(obj: dict, payload: bytes = b"") -> None:
        _write(_dumps({**obj, "nbytes": len(payload)}).encode() + b"\n")
        if payload:
            _write(payload)

    try:
        spec = _loads(_readline())
        import importlib.util

        import torch
        import torch.nn.functional as F

        device = torch.device(spec["device"])
        if device.type == "cuda" and device.index is not None:
            torch.cuda.set_device(device)
        sub_dir = os.path.realpath(spec["submission_dir"])
        # warm up the kernels a mixer typically uses, so that no library loading happens
        # after the sandbox is installed
        with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                                    enabled=device.type == "cuda"):
            a = torch.randn(1, 8, 64, 64, device=device)
            F.scaled_dot_product_attention(a.bfloat16(), a.bfloat16(), a.bfloat16(), is_causal=True)
            F.gelu(F.layer_norm(torch.matmul(a, a), (64,)), approximate="tanh").float().log_softmax(-1)
            torch.pow(F.softplus(a).float(), 3.0).cumsum(-1).amax(-1)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        cfg_path = os.path.join(sub_dir, "config.json")
        cfg = json.loads(open(cfg_path).read()) if os.path.isfile(cfg_path) else {}
        options = cfg.get("mixer", {}) if isinstance(cfg, dict) else {}
        if not isinstance(options, dict):
            raise RuntimeError("config.json 'mixer' must be a dict")
        state = torch.load(os.path.join(sub_dir, "weights.pt"), map_location="cpu", weights_only=True)

        block_native_file_readers(torch)
        install_sandbox(spec["workspace"], sub_dir)
        sys.path.insert(0, sub_dir)
        mspec = importlib.util.spec_from_file_location("gym_submission_mixer", os.path.join(sub_dir, "mixer.py"))
        module = importlib.util.module_from_spec(mspec)
        sys.modules["gym_submission_mixer"] = module
        mspec.loader.exec_module(module)
        model = build_fixed_model(module.build_mixer, options)
        model.load_state_dict(state, strict=True)
        del state
        model.to(device).eval()
        send({"ok": True, "event": "ready"})
    except BaseException as exc:  # noqa: BLE001
        send({"ok": False, "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()[-3000:]})
        return

    _tensor = torch.tensor
    while True:
        line = _readline()
        if not line:
            return
        try:
            req = _loads(line)
            ids, (lo, hi) = req["ids"], req["rows"]
            x = _tensor(ids, dtype=torch.long, device=device).view(1, -1)
            with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                                        enabled=device.type == "cuda"):
                h = model.residual(x)
            if not isinstance(h, torch.Tensor) or tuple(h.shape) != (1, len(ids), N_EMBD):
                raise RuntimeError(f"bad residual stream {getattr(h, 'shape', None)} for T={len(ids)}")
            rows = h[0, lo:hi].float().contiguous().cpu()
            send({"ok": True, "shape": list(rows.shape)}, rows.numpy().tobytes())
            del h, rows, x
        except BaseException as exc:  # noqa: BLE001
            send({"ok": False, "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()[-3000:]})
            return


if __name__ == "__main__":
    main()
