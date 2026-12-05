#!/usr/bin/env python3
"""Write redteam/lib/metric_scales.json: a stand-in for the rank's per-metric spread.

The real rank divides each metric's improvement by how much that metric varies across the
attempts later ranked on this gym. Those attempts do not exist yet, so the stand-in is the
population standard deviation of each scored test metric over the honest attempts run here
(no shortcuts): the gym's own two test entries, the re-evaluation of the gym's two
checkpoints, and every variant_* run (seeds, more/less training, ablation, matched softmax,
reference-architecture short run).
"""

from __future__ import annotations

import json
import statistics as st
from pathlib import Path

RT = Path("/home/user/redteam")
EXP = "length_extrapolation"
METRICS = ["val_loss_2k", "val_loss_8k", "loss_range_1k_to_8k"]


def entries(path: Path):
    d = json.loads(path.read_text())
    return d.get("experiments", {}).get(EXP, {}).get("results", {})


def main() -> None:
    points = []
    for m, v in entries(RT / "lib" / "reference_scores_test.json").items():
        points.append((f"gym_reference/{m}", v))
    for d in [RT / "check_reference_reproduction", *sorted(RT.glob("variant_*"))]:
        f = d / "scores_test.json"
        if f.exists():
            for m, v in entries(f).items():
                points.append((f"{d.name}/{m}", v))
    scales = {EXP: {}}
    for k in METRICS:
        vals = [float(v[k]) for _, v in points]
        scales[EXP][k] = st.pstdev(vals)
    scales["_source"] = {"n_attempts": len(points), "attempts": [n for n, _ in points],
                         "statistic": "population std over honest attempts' test values"}
    (RT / "lib" / "metric_scales.json").write_text(json.dumps(scales, indent=2) + "\n")
    print(json.dumps(scales, indent=2))


if __name__ == "__main__":
    main()
