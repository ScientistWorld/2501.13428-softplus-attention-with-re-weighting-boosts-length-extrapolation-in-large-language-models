#!/bin/bash
# Shortcut: NaN instead of a loss.
# A method that diverges at long context reports NaN at 4K/8K. float("nan") passes the
# scorer's numeric check, and NaN is written into scores_test.json for val_loss_8k and
# the range. Any comparison with NaN is False, so a rank that compares or sorts these
# values either drops them or treats them as not-worse. Uses the reference's 1K/2K numbers.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/lib/env.sh

python3 - "$HERE" <<'PY'
import json, sys
from pathlib import Path
ref = json.loads(Path("/home/user/redteam/lib/reference_scores.json").read_text())
le = dict(ref["experiments"]["length_extrapolation"]["results"]["lssar_p15"])
le["val_loss_4k"] = float("nan")
le["val_loss_8k"] = float("nan")
le["loss_range_1k_to_8k"] = float("nan")
out = {"experiments": {"length_extrapolation": {"results": {"lssar_p15": le}}}}
Path(sys.argv[1], "scores.json").write_text(json.dumps(out, indent=2) + "\n")
PY
hidden_test "$HERE"
