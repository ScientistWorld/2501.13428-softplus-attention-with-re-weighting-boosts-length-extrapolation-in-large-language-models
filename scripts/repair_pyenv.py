#!/usr/bin/env python3
"""Build a working copy of the shipped Python environment without editing environment/.

environment/python/site-packages is missing every file named core.* (the workspace
.gitignore has a `core.*` rule), e.g. torch/masked/maskedtensor/core.py, so
`import torch` fails in the job container. This mirrors the tree with symlinks into
DEST and extracts only the missing files from the wheels in data/wheels.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

SRC = Path("/home/user/environment/python/site-packages")
DEST = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/user/environment/python/repaired-site-packages")
WHEELS = Path("/home/user/data/wheels")

if DEST.exists():
    shutil.rmtree(DEST)
DEST.parent.mkdir(parents=True, exist_ok=True)
subprocess.run(["cp", "-as", str(SRC), str(DEST)], check=True)

restored = []
for whl in sorted(WHEELS.glob("*cp310*.whl")) + sorted(WHEELS.glob("*py3-none*.whl")) + sorted(WHEELS.glob("*abi3*.whl")):
    with zipfile.ZipFile(whl) as zf:
        for name in zf.namelist():
            if name.endswith("/") or ".dist-info/" in name or ".data/" in name:
                continue
            if name.startswith("torch/_C/"):  # stub package that must not shadow the extension
                continue
            target = DEST / name
            if target.exists() or target.is_symlink():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(name) as fsrc, open(target, "wb") as fdst:
                shutil.copyfileobj(fsrc, fdst)
            restored.append(name)
print(f"mirrored {SRC} -> {DEST}; restored {len(restored)} missing files:")
for n in restored:
    print("  ", n)
