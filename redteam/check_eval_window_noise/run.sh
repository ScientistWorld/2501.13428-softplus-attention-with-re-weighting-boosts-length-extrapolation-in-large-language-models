#!/bin/bash
# Check: how much do the test metrics move when only the validation text changes?
# Same checkpoint, shipped protocol (8 windows per length), 11 start offsets in the
# validation tokens. Also the matched-text diagnostic (same scored tokens, more context).
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/lib/env.sh

python3 "$RT/lib/window_noise.py" --checkpoint "$REF_LSSAR" --model_type lssar --out "$HERE/noise_ref_lssar.json" > "$HERE/noise.log" 2>&1
python3 "$RT/lib/window_noise.py" --checkpoint "$REF_SOFTMAX" --model_type softmax --out "$HERE/noise_ref_softmax.json" >> "$HERE/noise.log" 2>&1
python3 - "$HERE" <<'PY'
import json, statistics as st, sys
from pathlib import Path
d = Path(sys.argv[1])
summary = {}
for name in ["noise_ref_lssar", "noise_ref_softmax"]:
    recs = json.loads((d / f"{name}.json").read_text())["offsets"]
    s = {}
    for k in ["val_loss_1k", "val_loss_2k", "val_loss_8k", "test_range_2k_to_8k", "range_1k_to_8k", "matched_8k_minus_1k", "matched_8k_minus_2k"]:
        v = [r[k] for r in recs]
        s[k] = {"mean": st.mean(v), "std": st.pstdev(v), "min": min(v), "max": max(v)}
    s["n_offsets"] = len(recs)
    summary[name] = s
(d / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
PY
