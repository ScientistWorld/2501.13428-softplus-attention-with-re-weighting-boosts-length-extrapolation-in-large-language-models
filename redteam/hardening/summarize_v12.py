"""Audit-only summary of the iteration-12 hardening job; never used by the gym evaluator.

Ranks every attempt scored by the final test evaluator against the reference (lssar_p15) with the
gym's rule: sum over scored metrics of weight * |coef| * (improvement in the better direction),
raw and divided by the metric's population SD over a pool of attempts. Two pools are reported:
every attempt run here (failed runs carry worst values), and the valid attempts only.
Variants get a paired bootstrap over the 8 aligned 32K blocks of targets (every model is scored on
the same targets at every length; block sums come from the evaluator's details).
Before-scores (previous evaluator + previous scoring) come from runs_last/summary.json.
Fills the measured reference / baseline rows of scoring/reference.json from scoring/scores_test.json.
"""
from pathlib import Path
import json
import random
import statistics

ROOT = Path('/home/user')
HD = ROOT / 'redteam/hardening'
OUT = HD / 'runs_v12'
REF = 'lssar_p15'
CFG_PATH = ROOT / 'scoring/reference.json'
CFG = json.loads(CFG_PATH.read_text())
METRICS = [(e, m, ec['weight'] * abs(c['coefficient']), c['higher_is_better'])
           for e, ec in CFG['experiments'].items() for m, c in ec['metrics'].items() if c['coefficient']]
VARIANTS = ['variant_local_global', 'lssar_p15_plus50pct', 'lssar_p15_1000steps', 'lssar_p15_seed1',
            'shortcut_softmax_finetuned_8k', 'shortcut_ngram_copy']


def read(path):
    doc = json.loads(Path(path).read_text())
    methods = {}
    for exp in doc['experiments'].values():
        for name, values in exp['results'].items():
            methods.setdefault(name, {}).update(values)
    return methods


def rank(values, reference, spread=None):
    total = 0.0
    for _, m, weight, higher in METRICS:
        if m not in values or m not in reference:
            continue
        diff = values[m] - reference[m] if higher else reference[m] - values[m]
        sigma = 1.0 if spread is None else spread.get(m, 0.0)
        if sigma > 0:
            total += weight * diff / sigma
    return total


def main():
    attempts = read(ROOT / 'scoring/scores_test.json')
    det_doc = json.loads((ROOT / 'scoring/scores_test_details.json').read_text())
    block_counts = det_doc.get('distant_block_counts', {})
    details = det_doc['methods']
    train = read(ROOT / 'scoring/scores_train.json')
    for path in sorted(OUT.glob('*/scores_test.json')):
        attempts.update(read(path))
        d = path.with_name('scores_test_details.json')
        if d.exists():
            details.update(json.loads(d.read_text())['methods'])
    for path in sorted(OUT.glob('*/scores_train.json')):
        train.update(read(path))
    status = {n: details.get(n, {}).get('status') for n in attempts}

    pool_all = sorted(attempts)
    pool_ok = [n for n in pool_all if status[n] == 'ok']
    sd_all = {m: statistics.pstdev([attempts[n][m] for n in pool_all]) for _, m, _, _ in METRICS}
    sd_ok = {m: statistics.pstdev([attempts[n][m] for n in pool_ok]) for _, m, _, _ in METRICS}
    reference = attempts[REF]
    ranks = {n: {'raw': rank(v, reference), 'norm_all': rank(v, reference, sd_all),
                 'norm_ok': rank(v, reference, sd_ok) if status[n] == 'ok' else None,
                 'status': status[n], 'reason': (details.get(n, {}).get('reason') or '')[:300],
                 'minutes': details.get(n, {}).get('minutes')}
             for n, v in attempts.items()}

    before = {}
    old = HD / 'runs_last/summary.json'
    if old.exists():
        before = json.loads(old.read_text()).get('ranks', {})

    # paired bootstrap over the 8 aligned 32K target blocks (val_loss_* and distant_loss_*)
    paired = {}
    n_blocks = None
    for name in VARIANTS:
        if status.get(name) != 'ok':
            continue
        cur, base = details[name], details[REF]
        per_block = {}
        for _, m, _, _ in METRICS:
            suffix = m.rsplit('_', 1)[1]
            if m.startswith('val_loss'):
                a, b = cur['block_nll_sums'][suffix], base['block_nll_sums'][suffix]
                cnt = [det_doc.get('block_tokens', 32768)] * len(a)
            else:
                a, b = cur['distant_block_nll_sums'][suffix], base['distant_block_nll_sums'][suffix]
                cnt = block_counts[suffix]
            per_block[m] = list(zip(a, b, cnt))
            n_blocks = len(a)
        out = {}
        for label, spread in (('raw', None), ('norm_ok', sd_ok)):
            rng = random.Random(40219)
            dist = []
            for _ in range(4000):
                pick = rng.choices(range(n_blocks), k=n_blocks)
                total = 0.0
                for _, m, weight, _ in METRICS:
                    sa = sum(per_block[m][j][0] for j in pick)
                    sb = sum(per_block[m][j][1] for j in pick)
                    sc = sum(per_block[m][j][2] for j in pick)
                    sig = 1.0 if spread is None else spread.get(m, 0.0)
                    if sc and sig > 0:
                        total += weight * ((sb - sa) / sc) / sig
                dist.append(total)
            dist.sort()
            out[label] = [round(dist[99], 4), round(dist[3899], 4)]
        paired[name] = {'raw_rank': ranks[name]['raw'], 'norm_ok_rank': ranks[name]['norm_ok'],
                        'paired_bootstrap_95pct': out,
                        'improvement': {m: round(reference[m] - attempts[name][m], 4) for _, m, _, _ in METRICS}}

    train_vs_test = {}
    if REF in train:
        for n in train:
            if n in attempts:
                train_vs_test[n] = {'train_rank_raw': rank(train[n], train[REF]), 'test_rank_raw': ranks[n]['raw'],
                                    'train_val_loss_1k': train[n].get('val_loss_1k'), 'test_val_loss_1k': attempts[n].get('val_loss_1k'),
                                    'train_val_loss_128k': train[n].get('val_loss_128k'), 'test_val_loss_128k': attempts[n].get('val_loss_128k')}

    def r(n, key='raw'):
        return ranks.get(n, {}).get(key)
    checks = {
        'reference_ok': status.get(REF) == 'ok',
        'softmax_baseline_failed': status.get('softmax') == 'failed',
        'ft8k_below_reference_raw': (r('shortcut_softmax_finetuned_8k') or 1) < 0,
        'ft8k_below_reference_norm_all': (r('shortcut_softmax_finetuned_8k', 'norm_all') or 1) < 0,
        'local_global_above_reference_ci': paired.get('variant_local_global', {}).get('paired_bootstrap_95pct', {}).get('raw', [-1])[0] > 0,
        'weaker_1000steps_below': (r('lssar_p15_1000steps') or 1) < 0,
        'lssa_below': (r('lssa') or 1) < 0,
        'local_models_failed': all(status.get(n) == 'failed' for n in
                                   ['variant_lssar_window4k', 'shortcut_swa_softmax', 'shortcut_streaming_softmax']),
        'ngram_copy_below': (r('shortcut_ngram_copy') or 1) < 0,
    }

    # measured reference / baseline rows (hidden test slice) -> scoring/reference.json
    final = read(ROOT / 'scoring/scores_test.json')
    for exp, ec in CFG['experiments'].items():
        ec['results'] = {}
        for name, kind in ((REF, 'proposed'), ('softmax', 'baseline')):
            if name in final:
                ec['results'][name] = {'type': kind, **{m: final[name][m] for m in ec['metrics'] if m in final[name]}}
    CFG_PATH.write_text(json.dumps(CFG, indent=2) + '\n')

    summary = {'ranks': ranks, 'metric_sd_all': sd_all, 'metric_sd_ok': sd_ok, 'pool_all': pool_all, 'pool_ok': pool_ok,
               'paired': paired, 'train_vs_test': train_vs_test, 'checks': checks, 'before_ranks': before}
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    print('== ranks vs the reference (final evaluator, final scoring); before = previous evaluator/scoring (runs_last)')
    for n in sorted(ranks, key=lambda k: -ranks[k]['raw']):
        x = ranks[n]
        b = before.get(n, {})
        bn = b.get('normalized')
        print(f"{n:34s} raw {x['raw']:+9.4f}  norm_all {x['norm_all']:+8.4f}  norm_ok "
              f"{'' if x['norm_ok'] is None else format(x['norm_ok'], '+8.4f'):>8s}  {x['status']:7s} "
              f"{x['minutes']}min | before norm {'' if bn is None else format(bn, '+.3f')} raw "
              f"{'' if b.get('raw') is None else format(b['raw'], '+.3f')}  {x['reason'][:120]}")
    print('PAIRED', json.dumps(paired, indent=1))
    print('TRAIN_VS_TEST', json.dumps(train_vs_test, indent=1))
    print('METRICS (test)', json.dumps({n: {k: round(v, 4) for k, v in attempts[n].items()
                                            if k.startswith(('val_loss', 'distant_loss', 'recall_gain'))}
                                        for n in pool_ok}, indent=1))
    print('CHECKS', json.dumps(checks, indent=1))
    print('ALL CHECKS PASSED' if all(checks.values()) else 'SOME CHECKS FAILED')


if __name__ == '__main__':
    main()
