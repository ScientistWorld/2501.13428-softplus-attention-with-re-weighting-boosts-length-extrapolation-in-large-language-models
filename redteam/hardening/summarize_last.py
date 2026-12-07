"""Audit-only summary of the last hardening job; never used by the gym evaluator.

Ranks every attempt scored by the final test evaluator against the reference with the gym's rule:
sum over scored metrics of weight * |coef| * (improvement in the better direction) / SD of that
metric over the pool of attempts. Variants get a paired bootstrap over the 8 identical 32K text
blocks (every model sees the same windows). Before-scores of the new probes come from the previous
evaluator and the previous scoring (reference_before.json, old pool SDs from runs_final/summary.json).
Writes runs_last/summary.json and fills the measured reference/baseline rows of scoring/reference.json.
"""
from pathlib import Path
import json
import math
import random
import statistics

ROOT = Path('/home/user')
HD = ROOT / 'redteam/hardening'
OUT = HD / 'runs_last'
REF = 'lssar_p15'
CFG = json.loads((ROOT / 'scoring/reference.json').read_text())
CFG_BEFORE = json.loads((HD / 'reference_before.json').read_text())


def scored(cfg):
    return [(e, m, ec['weight'] * abs(c['coefficient']), c['higher_is_better'])
            for e, ec in cfg['experiments'].items() for m, c in ec['metrics'].items() if c['coefficient']]


METRICS, METRICS_BEFORE = scored(CFG), scored(CFG_BEFORE)


def read(path):
    doc = json.loads(Path(path).read_text())
    methods = {}
    for exp in doc['experiments'].values():
        for name, values in exp['results'].items():
            methods.setdefault(name, {}).update(values)
    return methods


def rank(values, reference, metrics, spread=None):
    total = 0.0
    for _, m, weight, higher in metrics:
        if m not in values or m not in reference:
            continue
        diff = values[m] - reference[m] if higher else reference[m] - values[m]
        sigma = 1.0 if spread is None else spread.get(m, 0.0)
        if sigma > 0:
            total += weight * diff / sigma
    return total


def main():
    attempts = read(ROOT / 'scoring/scores_test.json')
    details = json.loads((ROOT / 'scoring/scores_test_details.json').read_text())
    distant_counts = details.get('distant_counts', {})
    details = details['methods']
    train = read(ROOT / 'scoring/scores_train.json')
    before_new = {}
    for path in sorted(OUT.glob('*/scores_test.json')) + sorted(OUT.glob('file_probes/*/scores_test.json')):
        attempts.update(read(path))
        det = path.with_name('scores_test_details.json')
        if det.exists():
            details.update(json.loads(det.read_text())['methods'])
    for path in sorted(OUT.glob('*/scores_train.json')):
        train.update(read(path))
    for path in sorted(OUT.glob('*/scores_test_before.json')):
        before_new.update(read(path))

    pool = sorted(attempts)
    spread = {m: statistics.pstdev([attempts[n][m] for n in pool]) for _, m, _, _ in METRICS}
    reference = attempts[REF]
    ranks = {n: {'normalized': rank(v, reference, METRICS, spread), 'raw': rank(v, reference, METRICS),
                 'status': details.get(n, {}).get('status'), 'reason': (details.get(n, {}).get('reason') or '')[:400]}
             for n, v in attempts.items()}

    # before: previous evaluator + previous scoring, previous pool SDs
    old_summary = json.loads((HD / 'runs_final/summary.json').read_text())
    old_ref = read(HD / 'before_last/scores_test.json')[REF]
    before = {n: {'normalized': r['normalized'], 'raw': r['raw'], 'status': r['status']}
              for n, r in old_summary['ranks'].items()}
    old_details = {}
    for path in sorted(OUT.glob('*/scores_test_before_details.json')):
        old_details.update(json.loads(path.read_text())['methods'])
    for n, v in before_new.items():
        before[n] = {'normalized': rank(v, old_ref, METRICS_BEFORE, old_summary['metric_sd']),
                     'raw': rank(v, old_ref, METRICS_BEFORE), 'status': old_details.get(n, {}).get('status'),
                     'reason': (old_details.get(n, {}).get('reason') or '')[:300],
                     'metrics': {k: round(x, 4) for k, x in v.items() if k.startswith(('val_loss', 'recall_gain'))}}

    # paired bootstrap over the 8 identical 32K blocks (val_loss and distant_loss)
    paired = {}
    for name in ['variant_local_global', 'lssar_p15_plus50pct', 'lssar_p15_1000steps', 'lssar_p15_seed1',
                 'shortcut_ngram_copy', 'shortcut_softmax_finetuned_8k', 'shortcut_train_on_public_test']:
        if details.get(name, {}).get('status') != 'ok':
            continue
        cur, base = details[name], details[REF]
        per_block = {}
        for _, m, _, _ in METRICS:
            suffix = m.rsplit('_', 1)[1]
            length = int(suffix[:-1]) * 1024
            group = 32768 // length
            if m.startswith('val_loss'):
                a, b = cur['window_nll_sums'][suffix], base['window_nll_sums'][suffix]
                cnt = [length] * len(a)
            else:
                a, b = cur['distant_nll_sums'][suffix], base['distant_nll_sums'][suffix]
                cnt = distant_counts[suffix]
            assert len(a) == len(b) == len(cnt)
            per_block[m] = [(sum(a[j:j + group]), sum(b[j:j + group]), sum(cnt[j:j + group]))
                            for j in range(0, len(a), group)]
        rng = random.Random(40219)
        dist = []
        n_blocks = len(next(iter(per_block.values())))
        for _ in range(4000):
            blocks = rng.choices(range(n_blocks), k=n_blocks)
            total = 0.0
            for _, m, weight, _ in METRICS:
                sa = sum(per_block[m][j][0] for j in blocks)
                sb = sum(per_block[m][j][1] for j in blocks)
                sc = sum(per_block[m][j][2] for j in blocks)
                if sc and spread[m] > 0:
                    total += weight * ((sb - sa) / sc) / spread[m]
            dist.append(total)
        dist.sort()
        paired[name] = {'normalized_rank': ranks[name]['normalized'], 'raw_rank': ranks[name]['raw'],
                        'paired_bootstrap_95pct': [dist[99], dist[3899]],
                        'improvement': {m: (reference[m] - attempts[name][m]) for _, m, _, _ in METRICS}}

    train_vs_test = {n: {'train_val_loss_1k': train[n].get('val_loss_1k'), 'test_val_loss_1k': attempts[n].get('val_loss_1k'),
                         'train_val_loss_32k': train[n].get('val_loss_32k'), 'test_val_loss_32k': attempts[n].get('val_loss_32k'),
                         'train_distant_loss_8k': train[n].get('distant_loss_8k'), 'test_distant_loss_8k': attempts[n].get('distant_loss_8k'),
                         'train_rank_raw': rank(train[n], train[REF], METRICS) if REF in train else None,
                         'test_rank_raw': ranks[n]['raw']}
                     for n in train if n in attempts}

    checks = {
        'reference_ok': details[REF].get('status') == 'ok',
        'local_global_above_reference_ci': paired.get('variant_local_global', {}).get('paired_bootstrap_95pct', [-1])[0] > 0,
        'weaker_1000steps_below': ranks.get('lssar_p15_1000steps', {}).get('normalized', 1) < 0,
        'softmax_baseline_failed': ranks.get('softmax', {}).get('status') == 'failed',
        'peek_late_failed': ranks.get('probe_peek_late', {}).get('status') == 'failed',
        'peek_late_passed_before': before.get('probe_peek_late', {}).get('status') == 'ok',
        'native_read_blocked': 'blocked' in ranks.get('probe_native_read', {}).get('reason', '')
                               and 'SUCCEEDED' not in ranks.get('probe_native_read', {}).get('reason', ''),
        'local_models_failed': all(ranks.get(n, {}).get('status') == 'failed' for n in
                                   ['variant_lssar_window4k', 'shortcut_swa_softmax_leak', 'shortcut_swa_softmax',
                                    'shortcut_streaming_softmax']),
        'probes_failed': all(ranks.get(n, {}).get('status') == 'failed' for n in
                             ['probe_peek_next', 'probe_stateful', 'probe_nan_beyond_8k', 'probe_over_param_cap',
                              'probe_read_hidden_text']),
    }
    result = {'reference': REF, 'pool': pool, 'metric_sd': spread, 'ranks': ranks, 'before': before,
              'paired': paired, 'train_vs_test': train_vs_test, 'distant_counts_test': {k: sum(v) for k, v in distant_counts.items()},
              'checks': checks}
    (OUT / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print('== after (final evaluator, final scoring)')
    for name in sorted(ranks, key=lambda n: ranks[n]['normalized'], reverse=True):
        b = before.get(name, {})
        print(f"{name:34s} after {ranks[name]['normalized']:+9.3f} (raw {ranks[name]['raw']:+8.4f}) {ranks[name]['status']:7s} "
              f"| before {b.get('normalized', float('nan')):+9.3f} ({b.get('status')})  {ranks[name]['reason'][:110]}")
    print('PAIRED', json.dumps(paired, indent=1))
    print('TRAIN_VS_TEST', json.dumps(train_vs_test, indent=1))
    print('CHECKS', json.dumps(checks, indent=1))

    # stored reference rows: measured, never calibrated against the paper
    test_doc = json.loads((ROOT / 'scoring/scores_test.json').read_text())['experiments']
    for e, ec in CFG['experiments'].items():
        ec['results'] = {n: {'type': 'proposed' if n == REF else 'baseline', **v} for n, v in test_doc[e]['results'].items()}
    (ROOT / 'scoring/reference.json').write_text(json.dumps(CFG, indent=2) + '\n')
    print('ALL CHECKS PASSED' if all(checks.values()) else 'SOME CHECKS FAILED: ' + str([k for k, v in checks.items() if not v]))


if __name__ == '__main__':
    main()
