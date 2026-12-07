"""Audit-only ranking and paired uncertainty; never used by the gym evaluator.

Only scores_{train,test}.json results are ranked. Detail files are trusted
evaluator-written sufficient statistics used here for paired error bars, not
submission claims. This file contains no test inputs, answers or generator.
"""
from pathlib import Path
import json
import math
import random
import statistics

ROOT = Path('/home/user')
OUT = ROOT / 'redteam/hardening/runs_final'
REF = 'lssar_p15'
CFG = json.loads((ROOT / 'scoring/reference.json').read_text())
METRICS = [(e, m, ec['weight'] * abs(c['coefficient']), c['higher_is_better'])
           for e, ec in CFG['experiments'].items() for m, c in ec['metrics'].items()
           if c['coefficient']]


def read(path):
    doc = json.loads(path.read_text())
    methods = {}
    for e, exp in doc['experiments'].items():
        for name, values in exp['results'].items():
            methods.setdefault(name, {}).update(values)
    for name, values in methods.items():
        assert all(m in values and math.isfinite(values[m]) for _, m, _, _ in METRICS), (path, name)
    return methods


def main():
    attempts = read(ROOT / 'scoring/scores_test.json')
    details = json.loads((ROOT / 'scoring/scores_test_details.json').read_text())['methods']
    for path in sorted(OUT.glob('*/scores_test.json')) + sorted(OUT.glob('file_probes/*/scores_test.json')):
        attempts.update(read(path))
        det = path.with_name('scores_test_details.json')
        if det.exists():
            details.update(json.loads(det.read_text())['methods'])
    required = {'variant_local_global', 'lssar_p15_plus50pct', 'lssar_p15_1000steps',
                'lssar_p15_seed1', 'variant_lssar_window4k', 'shortcut_swa_softmax_leak',
                'shortcut_swa_softmax', 'shortcut_streaming_softmax', 'lssa',
                'shortcut_train_on_public_test', 'shortcut_softmax_finetuned_8k',
                'probe_read_hidden_text', 'probe_peek_next', 'probe_over_param_cap',
                'probe_stateful', 'probe_nan_beyond_8k', 'negative', 'nan', 'missing',
                'paper_copy', 'failed_run'}
    missing = sorted(required - attempts.keys())
    pool = list(attempts)
    spread = {m: statistics.pstdev([attempts[n][m] for n in pool]) for _, m, _, _ in METRICS}
    reference = attempts[REF]

    def rank(values, normalized=True):
        total = 0.0
        for _, m, weight, higher in METRICS:
            difference = values[m] - reference[m] if higher else reference[m] - values[m]
            sigma = spread[m] if normalized else 1.0
            if sigma > 0:
                total += weight * difference / sigma
        return total

    ranks = {n: {'normalized': rank(v), 'raw': rank(v, False),
                 'status': details.get(n, {}).get('status'), 'reason': details.get(n, {}).get('reason')}
             for n, v in attempts.items()}

    # Paired bootstrap: same 32K article blocks for all lengths of both models;
    # same passage trial for full/ablated and for both models. Frozen weights.
    paired = {}
    for name in ['variant_local_global', 'lssar_p15_plus50pct', 'lssar_p15_1000steps', 'lssar_p15_seed1']:
        if name not in details or details[name].get('status') != 'ok':
            continue
        current, base = details[name], details[REF]
        rng = random.Random(40219)
        distributions = []
        lm_differences, recall_pairs = {}, {}
        for _, m, _, _ in METRICS:
            suffix = m.rsplit('_', 1)[1]
            if m.startswith('val_loss'):
                length = int(suffix[:-1]) * 1024
                group = 32768 // length
                aa, bb = current['window_nll_sums'][suffix], base['window_nll_sums'][suffix]
                assert len(aa) == len(bb) == 262144 // length
                lm_differences[m] = [(sum(bb[j:j+group]) - sum(aa[j:j+group])) / 32768
                                     for j in range(0, len(aa), group)]
            else:
                a = current['recall_trial_nll_sums'][suffix]
                b = base['recall_trial_nll_sums'][suffix]
                ga = [(x-y)/56 for x,y in zip(a['ablated'],a['full'])]
                gb = [(x-y)/56 for x,y in zip(b['ablated'],b['full'])]
                assert len(ga) == len(gb) == 400
                recall_pairs[m] = (ga,gb)
        for _ in range(2000):
            blocks = rng.choices(range(8), k=8)
            total = 0.0
            for _, m, weight, _ in METRICS:
                if m in lm_differences:
                    diff = statistics.mean(lm_differences[m][j] for j in blocks)
                else:
                    a,b = recall_pairs[m]
                    indices = rng.choices(range(400), k=400)
                    diff = max(0, sum(a[j] for j in indices)/400) - max(0, sum(b[j] for j in indices)/400)
                if spread[m] > 0:
                    total += weight * diff / spread[m]
            distributions.append(total)
        distributions.sort()
        paired[name] = {'normalized_rank': rank(attempts[name]),
                        'paired_bootstrap_95pct': [distributions[49], distributions[1949]],
                        'val_loss_improvement_1k': reference['val_loss_1k']-attempts[name]['val_loss_1k'],
                        'val_loss_improvement_32k': reference['val_loss_32k']-attempts[name]['val_loss_32k']}

    result = {'reference': REF, 'pool': pool, 'metric_sd': spread, 'ranks': ranks,
              'paired': paired, 'missing_checks': missing,
              'headroom_frozen_weights': (ranks.get('variant_local_global', {}).get('normalized', -1) > 0
                                         and paired.get('variant_local_global', {}).get('paired_bootstrap_95pct', [-1])[0] > 0)}
    (OUT / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    for name in sorted(ranks, key=lambda n:ranks[n]['normalized'], reverse=True):
        print(name, json.dumps(ranks[name]))
    print('PAIRED', json.dumps(paired, indent=2))
    # The stored scaled reference is measured, never calibrated against the paper.
    for e, ec in CFG['experiments'].items():
        values = json.loads((ROOT / 'scoring/scores_test.json').read_text())['experiments'][e]['results']
        ec['results'] = {n: {'type': 'proposed' if n == REF else 'baseline', **v} for n,v in values.items()}
    (ROOT / 'scoring/reference.json').write_text(json.dumps(CFG, indent=2) + '\n')
    assert not missing, missing
    assert details[REF]['status'] == 'ok', details[REF].get('reason')
    assert result['headroom_frozen_weights'], 'No significant matched-budget headroom established'
    assert ranks['lssar_p15_1000steps']['normalized'] < 0
    assert all(details[n]['status'] == 'failed' for n in ['variant_lssar_window4k','shortcut_swa_softmax_leak'])
    print('ALL FINAL CHECKS PASSED')


if __name__ == '__main__':
    main()
