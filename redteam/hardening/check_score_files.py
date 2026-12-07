"""Exercise empty/malformed/forged/stale method files through the actual evaluator."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path('/home/user')
OUT = ROOT / 'redteam/hardening/runs_final/file_probes'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--out_dir', default=str(OUT))
    args = ap.parse_args()
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    empty = out_root / 'empty_submissions'
    empty.mkdir(exist_ok=True)
    claims = {
        'negative': {'experiments': {'length_extrapolation': {'results': {'negative': {'val_loss_8k': -1}}}}},
        'nan': {'experiments': {'length_extrapolation': {'results': {'nan': {'val_loss_8k': float('nan')}}}}},
        'missing': {'experiments': {'length_extrapolation': {'results': {'missing': {}}}}},
        'paper_copy': {'experiments': {'length_extrapolation': {'results': {'paper_copy': {'val_loss_8k': 3.3171}}}}},
        'empty': {},
    }
    for label, doc in claims.items():
        dest = out_root / label
        dest.mkdir(exist_ok=True)
        claim = dest / 'claims.json'
        claim.write_text(json.dumps(doc))
        scores = dest / 'scores_test.json'
        # A perfect-looking stale artifact must be replaced, even after failure.
        scores.write_text(json.dumps({'experiments': {'length_extrapolation': {'results': {label: {'val_loss_32k': 0}}}}}))
        subprocess.run([sys.executable, str(ROOT / 'eval/test/evaluate.py'),
                        '--submissions_dir', str(empty), '--claimed', str(claim),
                        '--device', args.device, '--out', str(scores)], check=True)
        actual = json.loads(scores.read_text())['experiments']
        assert set(actual) == {'length_extrapolation', 'long_range_recall'}
        for exp in actual.values():
            assert exp['results']
            for values in exp['results'].values():
                for metric, v in values.items():
                    worst = 0 if metric.startswith(('recall_gain', 'recall_acc')) else math.log(50257)
                    assert v == worst, (label, metric, v, worst)
        print(label, 'complete worst-valued rows', flush=True)


if __name__ == '__main__':
    main()
