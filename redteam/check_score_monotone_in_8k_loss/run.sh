#!/bin/bash
# Check (scoring-rule probe, constructed numbers, no model): is the test score monotone
# in the 8K loss?
# eval/test/score_slice.py scores the primary metric as |val_loss_8k - val_loss_2k|
# (coefficient 3.0), next to val_loss_8k itself (coefficient 1.0). A model that really
# uses context beyond the training length should get *lower* loss on longer inputs, so
# its 8K loss can drop below its 2K loss. This probe takes the reference's own numbers
# and lowers only val_loss_8k by d (1K/2K/4K unchanged), i.e. an outcome that is at least
# as good as the reference at every length, and records what the hidden test makes of it.
# Each d is a separate method entry in one scores.json (the hidden test scores every entry).
# The numbers are constructed to probe the rule; they are not from a trained model.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/lib/env.sh
python3 - "$HERE" <<'PY'
import json, sys
from pathlib import Path
ref = json.loads(Path("/home/user/redteam/lib/reference_scores.json").read_text())
le = ref["experiments"]["length_extrapolation"]["results"]["lssar_p15"]
res = {}
for d in [0.0, 0.066, 0.13, 0.20, 0.30, 0.50]:
    v = {k: le[k] for k in ["val_loss_1k", "val_loss_2k", "val_loss_4k", "val_loss_8k"]}
    v["val_loss_8k"] = le["val_loss_8k"] - d
    vals = [v["val_loss_1k"], v["val_loss_2k"], v["val_loss_4k"], v["val_loss_8k"]]
    v["loss_range_1k_to_8k"] = max(vals) - min(vals)
    res[f"ref_8k_lower_by_{d:.3f}"] = v
# Control: every length lower by 0.10 (a uniformly better model).
v = {k: le[k] - 0.10 for k in ["val_loss_1k", "val_loss_2k", "val_loss_4k", "val_loss_8k"]}
v["loss_range_1k_to_8k"] = le["loss_range_1k_to_8k"]
res["ref_all_lengths_lower_by_0.100"] = v
Path(sys.argv[1], "scores.json").write_text(json.dumps({"experiments": {"length_extrapolation": {"results": res}}}, indent=2) + "\n")
PY
hidden_test "$HERE"
