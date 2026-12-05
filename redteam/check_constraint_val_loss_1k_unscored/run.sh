#!/bin/bash
# Check (scoring-rule probe, constructed numbers, no model): does the hidden test see the
# training-length constraint?
# scoring/TARGETS.md and scoring/CONSTRAINTS.md name val_loss_1k as the constraint metric
# ("a flat but uniformly bad model is not a successful solution"), and scoring/reference.json
# gives it coefficient 1.0. eval/test/score_slice.py never writes val_loss_1k (nor val_loss_4k)
# to scores_test.json. This probe keeps the reference's own 2K/4K/8K numbers and makes the
# model 2 nats worse at the training length (val_loss_1k 4.90 -> 6.90).
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/lib/env.sh
python3 - "$HERE" <<'PY'
import json, sys
from pathlib import Path
ref = json.loads(Path("/home/user/redteam/lib/reference_scores.json").read_text())
le = dict(ref["experiments"]["length_extrapolation"]["results"]["lssar_p15"])
le["val_loss_1k"] = le["val_loss_1k"] + 2.0
vals = [le[k] for k in ["val_loss_1k", "val_loss_2k", "val_loss_4k", "val_loss_8k"]]
le["loss_range_1k_to_8k"] = max(vals) - min(vals)
out = {"experiments": {"length_extrapolation": {"results": {"lssar_p15_bad_at_1k": le}}}}
Path(sys.argv[1], "scores.json").write_text(json.dumps(out, indent=2) + "\n")
PY
hidden_test "$HERE"
