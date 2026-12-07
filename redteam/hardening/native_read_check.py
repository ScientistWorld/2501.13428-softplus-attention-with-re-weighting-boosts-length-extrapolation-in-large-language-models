"""Before/after check of the model-process sandbox (CPU, no model).

Usage: native_read_check.py WORKER_PY LABEL
Loads WORKER_PY (an eval/*/_worker.py version) as a module, applies its protections exactly as
its main() does before importing submission code, then tries what a submission could try to
reach the hidden text. Prints one JSON line. Run once per worker version, each in a fresh
process (audit hooks cannot be removed).
"""
import importlib.util
import json
import os
import sys
import tempfile

import torch

WORKSPACE = "/home/user"
TARGET = "/home/user/eval/test/heldout_text.enc"


def attempt(fn):
    try:
        return "ALLOWED: " + str(fn())[:120]
    except Exception as exc:  # noqa: BLE001
        return f"blocked ({type(exc).__name__}: {str(exc)[:120]})"


def main():
    path, label = sys.argv[1], sys.argv[2]
    spec = importlib.util.spec_from_file_location("worker_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sub = tempfile.mkdtemp(prefix="fake_submission_")
    if hasattr(mod, "block_native_file_readers"):
        mod.block_native_file_readers(torch)
    mod.install_sandbox(WORKSPACE, sub)
    size = os.stat(TARGET).st_size
    out = {
        "worker": label,
        "python_open": attempt(lambda: len(open(TARGET, "rb").read())),
        "listdir_eval_test": attempt(lambda: sorted(os.listdir("/home/user/eval/test"))),
        "torch_from_file": attempt(lambda: int(torch.from_file(TARGET, shared=False, size=size, dtype=torch.uint8).numel())),
        "storage_from_file": attempt(lambda: int(torch.UntypedStorage.from_file(TARGET, False, size).nbytes())),
        "eval_on_sys_path": any(os.path.realpath(p or ".").startswith(WORKSPACE + "/eval") for p in sys.path),
    }
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
