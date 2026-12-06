# Shared prologue of every wrapper mixer (prepended to each wrapper's mixer.py). The wrapper
# directory holds base_mixer.py (a copy of the wrapped submission's mixer.py), the base
# weights (symlink) and config.json {"mixer": base options + "wrap": wrapper options}.
import importlib.util as _ilu
import os as _os
import types as _types

import torch
import torch.nn as nn
import torch.nn.functional as F

_spec = _ilu.spec_from_file_location("gym_wrapped_base_mixer",
                                     _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "base_mixer.py"))
base = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(base)


def _base_mixer(n_embd, layer_idx, n_layer, options):
    opts = {k: v for k, v in options.items() if k != "wrap"}
    return base.build_mixer(n_embd, layer_idx, n_layer, opts), dict(options.get("wrap", {}))
