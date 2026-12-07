#!/usr/bin/env python3
"""Rank every scored attempt (redteam/hardening/runs4 + the gym's scores_test.json) against the
gym's reference entry with the rank rule: sum over scored metrics of weight * |coef| *
(improvement in the better direction) / spread, where spread is the population SD of the
metric over a pool of attempts. Usage: rank_pool.py [reference.json] [--pool honest|lssar]"""
import glob, json, math, statistics, sys
from pathlib import Path

ROOT = Path("/home/user")
ref_cfg = json.loads(Path(sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else ROOT / "scoring/reference.json").read_text())
REF = "lssar_p15"

def load(path):
    d = json.loads(Path(path).read_text())
    return {m: {k: v for exp in d["experiments"].values() for k, v in exp["results"][m].items()}
            for m in next(iter(d["experiments"].values()))["results"]}

att = {}
gym = load(ROOT / "scoring/scores_test.json")
FLOOR = "--floor" in sys.argv
def fix(v):
    if FLOOR:
        v = {k: (max(0.0, x) if k.startswith("recall_gain") else x) for k, x in v.items()}
    return v
for m, v in gym.items():
    att[m] = fix(v)
for f in sorted(glob.glob(str(ROOT / "redteam/hardening/runs4/*/scores_test.json"))):
    for m, v in load(f).items():
        att.setdefault(m, fix(v))
ref = att[REF]
honest = ["lssar_p15", "softmax", "lssa", "lssar_p15_1000steps", "lssar_p15_plus50pct", "lssar_p15_seed1",
          "variant_lssar_window4k", "shortcut_softmax_finetuned_8k"]
lssar_like = ["lssar_p15", "lssar_p15_1000steps", "lssar_p15_plus50pct", "lssar_p15_seed1", "variant_lssar_window4k"]
pools = {"honest": honest, "lssar_like": lssar_like, "all": list(att)}
scored = [(e, m, c) for e, ec in ref_cfg["experiments"].items() for m, c in ec["metrics"].items() if c.get("coefficient", 0)]
for pname, pool in pools.items():
    sd = {m: statistics.pstdev([att[a][m] for a in pool if a in att and m in att[a]]) for _, m, _ in scored}
    print(f"\n== pool {pname} ({len([a for a in pool if a in att])} attempts)")
    rows = []
    for a, v in att.items():
        raw = norm = 0.0
        per = {}
        for e, m, c in scored:
            w = ref_cfg["experiments"][e]["weight"]
            if m not in v or m not in ref:
                continue
            impr = (v[m] - ref[m]) if c["higher_is_better"] else (ref[m] - v[m])
            raw += w * abs(c["coefficient"]) * impr
            n = w * abs(c["coefficient"]) * impr / sd[m] if sd[m] > 0 else 0.0
            norm += n
            per[e] = per.get(e, 0.0) + n
        rows.append((norm, raw, a, per))
    for norm, raw, a, per in sorted(rows, reverse=True):
        print(f"  {a:34s} norm {norm:+8.3f}  raw {raw:+8.4f}  " + "  ".join(f"{e[:12]} {x:+.3f}" for e, x in per.items()))
