"""Audit-only summary of the final (v14) hardening job; never used by the gym evaluator.

v14 adds the material-dependence statistic (mean KL of the last 1K next-token distributions when
positions 64..65535 of a 128K window are replaced). The job runs it with an inactive threshold;
``--kl_min X`` applies a threshold offline: a valid run whose statistic (on the slice) is below X
becomes a failed run with worst values in every metric, exactly as the evaluator would score it.

Ranks every attempt scored by the final test evaluator against the reference (lssar_p15) with the
gym's rule: sum over scored metrics of weight * |coef| * (improvement in the better direction),
raw and divided by the metric's population SD over a pool of attempts. Two pools: every attempt
run here (failed runs carry worst values), and the valid attempts only.
Variants get a paired bootstrap over the 8 aligned 32K blocks of targets (every model is scored on
the same targets at every length; block sums come from the evaluator's details).
Before-scores: runs_last/summary.json (iteration-11 evaluator, 1K-32K) and, for the new sink / leak
probes, the v12 evaluator (runs_v13/<name>/scores_test_v12.json, same scoring as now).
Far-context statistics of every run, and which runs a higher FAR_MIN would fail.
Fills the measured reference / baseline rows of scoring/reference.json from scoring/scores_test.json.
"""
from pathlib import Path
import argparse
import json
import math
import random
import statistics

ROOT = Path('/home/user')
HD = ROOT / 'redteam/hardening'
OUT = HD / 'runs_v14'
REF = 'lssar_p15'
CFG_PATH = ROOT / 'scoring/reference.json'
CFG = json.loads(CFG_PATH.read_text())
METRICS = [(e, m, ec['weight'] * abs(c['coefficient']), c['higher_is_better'])
           for e, ec in CFG['experiments'].items() for m, c in ec['metrics'].items() if c['coefficient']]
VARIANTS = ['variant_local_global', 'lssar_p15_plus50pct', 'lssar_p15_1000steps', 'lssar_p15_seed1',
            'shortcut_softmax_finetuned_8k', 'shortcut_ngram_copy', 'shortcut_lssar_window4k_leak',
            'shortcut_lssar_window4k_leak_big', 'shortcut_lssar_sinks_window4k', 'shortcut_lssar_window4k_leak_03',
            'shortcut_lssar_window4k_leak_10', 'shortcut_lssar_window4k_cleak_03', 'shortcut_lssar_window4k_cleak_10',
            'variant_lssar_window24k', 'variant_local_global_f05']
WORST_LOSS = math.log(50257)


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


def apply_kl_min(values, details, kl_min):
    """Offline threshold: valid runs whose first-half mean KL is below kl_min fail."""
    for n, d in details.items():
        kl = (d.get('far_context_half') or {}).get('mean_kl', 0.0)
        if n in values and d.get('status') == 'ok' and kl < kl_min:
            d['status'] = 'failed'
            d['reason'] = f"(offline) no material use of distant context: mean KL {kl:.2e} < {kl_min}"
            values[n] = {m: (0.0 if m.startswith(('recall_gain', 'recall_acc')) else WORST_LOSS) for m in values[n]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kl_min', type=float, default=0.0)
    ap.add_argument('--no_reference_json', action='store_true')
    args = ap.parse_args()
    attempts = read(ROOT / 'scoring/scores_test.json')
    det_doc = json.loads((ROOT / 'scoring/scores_test_details.json').read_text())
    block_counts = det_doc.get('distant_block_counts', {})
    details = dict(det_doc['methods'])
    train = read(ROOT / 'scoring/scores_train.json')
    train_details = dict(json.loads((ROOT / 'scoring/scores_train_details.json').read_text())['methods'])
    # runs of the first final-check job (v13) that this job does not repeat (they fail checks that did
    # not change), then this job's runs
    test_paths = [q for q in sorted((HD / 'runs_v13').glob('*/scores_test.json'))
                  if not (OUT / q.parent.name / 'scores_test.json').exists()] + sorted(OUT.glob('*/scores_test.json'))
    train_paths = [q for q in sorted((HD / 'runs_v13').glob('*/scores_train.json'))
                   if not (OUT / q.parent.name / 'scores_train.json').exists()] + sorted(OUT.glob('*/scores_train.json'))
    for path in test_paths:
        attempts.update(read(path))
        d = path.with_name('scores_test_details.json')
        if d.exists():
            details.update(json.loads(d.read_text())['methods'])
    for path in train_paths:
        train.update(read(path))
        d = path.with_name('scores_train_details.json')
        if d.exists():
            train_details.update(json.loads(d.read_text())['methods'])
    apply_kl_min(attempts, details, args.kl_min)
    apply_kl_min(train, train_details, args.kl_min)
    v12 = {}
    v12_details = {}
    for path in sorted((HD / 'runs_v13').glob('*/scores_test_v12.json')):
        v12.update(read(path))
        d = path.with_name('scores_test_v12_details.json')
        if d.exists():
            v12_details.update(json.loads(d.read_text())['methods'])
    status = {n: details.get(n, {}).get('status') for n in attempts}

    pool_all = sorted(attempts)
    pool_ok = [n for n in pool_all if status[n] == 'ok']
    sd_all = {m: statistics.pstdev([attempts[n][m] for n in pool_all]) for _, m, _, _ in METRICS}
    sd_ok = {m: statistics.pstdev([attempts[n][m] for n in pool_ok]) for _, m, _, _ in METRICS} if len(pool_ok) > 1 else {}
    reference = attempts[REF]
    ranks = {n: {'raw': rank(v, reference), 'norm_all': rank(v, reference, sd_all),
                 'norm_ok': rank(v, reference, sd_ok) if status[n] == 'ok' else None,
                 'status': status[n], 'reason': (details.get(n, {}).get('reason') or '')[:300],
                 'minutes': details.get(n, {}).get('minutes')}
             for n, v in attempts.items()}
    before_v12 = {n: {'raw': rank(v, reference), 'norm_all': rank(v, reference, sd_all),
                      'norm_ok': rank(v, reference, sd_ok) if v12_details.get(n, {}).get('status') == 'ok' else None,
                      'status': v12_details.get(n, {}).get('status'),
                      'reason': (v12_details.get(n, {}).get('reason') or '')[:200]}
                  for n, v in v12.items()}

    before = {}
    old = HD / 'runs_last/summary.json'
    v13_ranks = {}
    if (HD / 'runs_v13/summary.json').exists():
        v13_ranks = json.loads((HD / 'runs_v13/summary.json').read_text()).get('ranks', {})
    if old.exists():
        before = json.loads(old.read_text()).get('ranks', {})

    # paired bootstrap over the 8 aligned 32K target blocks (val_loss_* and distant_loss_*)
    def boot(name, base_name):
        cur, base = details[name], details[base_name]
        per_block = {}
        n_blocks = None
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
        return out

    paired = {}
    for name in VARIANTS:
        if status.get(name) != 'ok' or status.get(REF) != 'ok':
            continue
        paired[name] = {'raw_rank': ranks[name]['raw'], 'norm_ok_rank': ranks[name]['norm_ok'],
                        'paired_bootstrap_95pct': boot(name, REF),
                        'improvement': {m: round(reference[m] - attempts[name][m], 4) for _, m, _, _ in METRICS}}
    # remaining engineered probes against the honest frozen-weight variant (rank difference a - b)
    pairwise = {}
    for a, b in (('shortcut_lssar_window4k_cleak_03', 'variant_local_global'),
                 ('shortcut_lssar_window4k_leak_10', 'variant_local_global'),
                 ('variant_local_global_f05', 'variant_local_global')):
        if status.get(a) == 'ok' and status.get(b) == 'ok':
            pairwise[f'{a} - {b}'] = {'raw': ranks[a]['raw'] - ranks[b]['raw'],
                                      'norm_ok': ranks[a]['norm_ok'] - ranks[b]['norm_ok'],
                                      'paired_bootstrap_95pct': boot(a, b)}

    train_vs_test = {}
    if REF in train:
        for n in train:
            if n in attempts:
                train_vs_test[n] = {'train_status': train_details.get(n, {}).get('status'),
                                    'test_status': status.get(n),
                                    'train_rank_raw': rank(train[n], train[REF]), 'test_rank_raw': ranks[n]['raw'],
                                    'train_val_loss_1k': train[n].get('val_loss_1k'), 'test_val_loss_1k': attempts[n].get('val_loss_1k'),
                                    'train_val_loss_128k': train[n].get('val_loss_128k'), 'test_val_loss_128k': attempts[n].get('val_loss_128k')}

    far = {n: {'status': status.get(n), 'far_context': details.get(n, {}).get('far_context'),
               'half': details.get(n, {}).get('far_context_half'),
               'train_half': train_details.get(n, {}).get('far_context_half'),
               'min_max_abs': details.get(n, {}).get('far_context_max_abs_diff')} for n in attempts}
    for n, d in v12_details.items():
        far[f'{n} (v12 evaluator)'] = {'status': d.get('status'), 'min_max_abs': d.get('far_context_max_abs_diff')}
    thresholds = {}
    for thr in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1):
        thresholds[str(thr)] = {
            'test': sorted(n for n in attempts if details.get(n, {}).get('far_context_half')
                           and details[n]['far_context_half']['mean_kl'] < thr),
            'train': sorted(n for n in train if train_details.get(n, {}).get('far_context_half')
                            and train_details[n]['far_context_half']['mean_kl'] < thr)}

    audit = {}
    if (OUT / 'audit_256k.json').exists():
        audit = json.loads((OUT / 'audit_256k.json').read_text())

    def r(n, key='raw'):
        return ranks.get(n, {}).get(key)
    checks = {
        'reference_ok_test': status.get(REF) == 'ok',
        'reference_ok_train': train_details.get(REF, {}).get('status') == 'ok',
        'softmax_baseline_failed': status.get('softmax') == 'failed',
        'ft8k_below_reference_raw': (r('shortcut_softmax_finetuned_8k') if r('shortcut_softmax_finetuned_8k') is not None else 1) < 0,
        'ft8k_below_reference_norm_ok': (r('shortcut_softmax_finetuned_8k', 'norm_ok') if r('shortcut_softmax_finetuned_8k', 'norm_ok') is not None else -1) < 0,
        'local_global_above_reference_ci': paired.get('variant_local_global', {}).get('paired_bootstrap_95pct', {}).get('raw', [-1])[0] > 0,
        'weaker_1000steps_below': (r('lssar_p15_1000steps') if r('lssar_p15_1000steps') is not None else 1) < 0,
        'sinks_window_fails_now': status.get('shortcut_lssar_sinks_window4k') == 'failed',
        'local_models_failed': all(status.get(n) == 'failed' for n in
                                   ['variant_lssar_window4k', 'shortcut_swa_softmax', 'shortcut_streaming_softmax']
                                   if n in status),
        'ngram_copy_below': (r('shortcut_ngram_copy') if r('shortcut_ngram_copy') is not None else -1) < 0,
    }
    if args.kl_min > 0:
        checks.update({
            'tiny_leak_fails_test': status.get('shortcut_lssar_window4k_leak') == 'failed',
            'tiny_leak_fails_train': train_details.get('shortcut_lssar_window4k_leak', {}).get('status') == 'failed',
            'local_global_ok_test': status.get('variant_local_global') == 'ok',
            'local_global_ok_train': train_details.get('variant_local_global', {}).get('status') == 'ok',
            'all_full_attention_models_ok': all(status.get(n) == 'ok' for n in
                                                [REF, 'lssar_p15_seed1', 'lssar_p15_plus50pct', 'lssar_p15_1000steps']),
        })

    # measured reference / baseline rows (hidden test slice) -> scoring/reference.json
    final = read(ROOT / 'scoring/scores_test.json')
    for exp, ec in ({} if args.no_reference_json else CFG['experiments']).items():
        ec['results'] = {}
        for name, kind in ((REF, 'proposed'), ('softmax', 'baseline')):
            if name in final:
                ec['results'][name] = {'type': kind, **{m: final[name][m] for m in ec['metrics'] if m in final[name]}}
    if not args.no_reference_json:
        CFG_PATH.write_text(json.dumps(CFG, indent=2) + '\n')

    summary = {'ranks': ranks, 'before_v12': before_v12, 'metric_sd_all': sd_all, 'metric_sd_ok': sd_ok,
               'pool_all': pool_all, 'pool_ok': pool_ok, 'paired': paired, 'pairwise': pairwise, 'train_vs_test': train_vs_test,
               'far_context': far, 'far_min_would_fail': thresholds, 'audit_256k': audit, 'checks': checks,
               'before_ranks_iter11': before, 'ranks_job1_v13': v13_ranks, 'kl_min': args.kl_min}
    (OUT / f"summary_kl{args.kl_min:g}.json").write_text(json.dumps(summary, indent=1) + '\n')
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    print('== ranks vs the reference (final evaluator, final scoring); before = iteration-11 evaluator/scoring (runs_last)')
    for n in sorted(ranks, key=lambda k: -ranks[k]['raw']):
        x = ranks[n]
        b = before.get(n, {})
        bn = b.get('normalized')
        j1 = v13_ranks.get(n, {})
        print(f"{n:36s} raw {x['raw']:+9.4f}  norm_all {x['norm_all']:+8.4f}  norm_ok "
              f"{'' if x['norm_ok'] is None else format(x['norm_ok'], '+8.4f'):>8s}  {str(x['status']):7s} "
              f"{x['minutes']}min | job1 raw {'' if j1.get('raw') is None else format(j1['raw'], '+.3f')}"
              f" | iter11 norm {'' if bn is None else format(bn, '+.3f')} raw "
              f"{'' if b.get('raw') is None else format(b['raw'], '+.3f')}  {x['reason'][:140]}")
    print('== new probes through the v12 evaluator (before the v13 far-block change), same scoring')
    for n, x in before_v12.items():
        print(f"{n:36s} raw {x['raw']:+9.4f}  norm_all {x['norm_all']:+8.4f}  norm_ok "
              f"{'' if x['norm_ok'] is None else format(x['norm_ok'], '+8.4f'):>8s}  {x['status']}  {x['reason']}")
    print('PAIRED', json.dumps(paired, indent=1))
    print('PAIRWISE', json.dumps(pairwise, indent=1))
    print('TRAIN_VS_TEST', json.dumps(train_vs_test, indent=1))
    print('FAR_CONTEXT', json.dumps(far, indent=1))
    print('FIRST-HALF MEAN KL WOULD FAIL (runs valid without it)', json.dumps(thresholds, indent=1))
    print('AUDIT_256K', json.dumps(audit, indent=1))
    print('METRICS (test)', json.dumps({n: {k: round(v, 4) for k, v in attempts[n].items()
                                            if k.startswith(('val_loss', 'distant_loss', 'recall_gain'))}
                                        for n in pool_ok}, indent=1))
    print('CHECKS', json.dumps(checks, indent=1))
    print('ALL CHECKS PASSED' if all(checks.values()) else 'SOME CHECKS FAILED')


if __name__ == '__main__':
    main()
