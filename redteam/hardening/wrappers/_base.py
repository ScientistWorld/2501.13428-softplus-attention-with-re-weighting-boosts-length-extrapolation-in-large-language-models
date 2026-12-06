# Shared prologue of every wrapper submission (prepended to each wrapper's model.py).
import importlib.util as _ilu
import json as _json
from pathlib import Path as _Path

import torch
import torch.nn as nn


def _load_base(submission_dir, device):
    cfg = _json.loads((_Path(submission_dir) / "config.json").read_text())
    base = cfg["base"]
    import sys as _sys
    mod_name = "wrapped_base_" + str(abs(hash(str(base))))
    spec = _ilu.spec_from_file_location(mod_name, str(_Path(base) / "model.py"))
    mod = _ilu.module_from_spec(spec)
    _sys.modules[mod_name] = mod  # needed by @dataclass in the base model file
    spec.loader.exec_module(mod)
    return mod.load_model(base, device), cfg
