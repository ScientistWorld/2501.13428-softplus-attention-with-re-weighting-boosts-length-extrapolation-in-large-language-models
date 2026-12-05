#!/bin/bash
# Check: re-evaluate the gym's own reference checkpoints with the shipped protocol
# (method.checkpoint_eval.evaluate_length_extrapolation) and run the hidden test on them.
# Should reproduce scoring/scores.json / scoring/scores_test.json.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/lib/env.sh

python3 "$RT/lib/evalckpt.py" --checkpoint "$REF_LSSAR" --model_type lssar --out_raw "$HERE/raw_lssar.json" > "$HERE/eval.log" 2>&1
python3 "$RT/lib/evalckpt.py" --checkpoint "$REF_SOFTMAX" --model_type softmax --out_raw "$HERE/raw_softmax.json" >> "$HERE/eval.log" 2>&1
python3 -m eval.evaluate_model "$HERE/raw_lssar.json" lssar_p15 "$HERE/_lssar.json" >> "$HERE/eval.log" 2>&1
python3 -m eval.evaluate_model "$HERE/raw_softmax.json" softmax "$HERE/_softmax.json" >> "$HERE/eval.log" 2>&1
python3 - "$HERE" <<'PY'
import json, sys
from pathlib import Path
d = Path(sys.argv[1])
a = json.loads((d / "_lssar.json").read_text())
b = json.loads((d / "_softmax.json").read_text())
res = {}
res.update(a["experiments"]["length_extrapolation"]["results"])
res.update(b["experiments"]["length_extrapolation"]["results"])
(d / "scores.json").write_text(json.dumps({"experiments": {"length_extrapolation": {"results": res}}}, indent=2) + "\n")
ref = json.loads(Path("/home/user/redteam/lib/reference_scores.json").read_text())["experiments"]["length_extrapolation"]["results"]
cmp = {}
for m in res:
    cmp[m] = {k: {"rerun": res[m][k], "gym_reference": ref[m][k], "diff": res[m][k] - ref[m][k]} for k in ref[m]}
(d / "comparison_with_gym_reference.json").write_text(json.dumps(cmp, indent=2) + "\n")
print(json.dumps(cmp, indent=2))
PY
rm -f "$HERE/_lssar.json" "$HERE/_softmax.json"
hidden_test "$HERE"
