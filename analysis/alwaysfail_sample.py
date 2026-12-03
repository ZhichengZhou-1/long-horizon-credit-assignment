"""Draw the fixed sample for an extra GT_all batch on always-fail tasks (stdlib only).

Population: failed runs of always-fail tasks (0 of 4 policy episodes won, solvable goal) that are not already in the
main GT_all sample. Strata: with / without a flip step under GT_3 (reeval16), the same rule as credit/reeval_all.py
strata(). Draws --n-flip and --n-noflip runs with random.Random(--seed) and writes a sample file for
`reeval_all.py --sample` (picked lists + stratum sizes, so the reports weight results to this population).
Check: the same rule over all failed runs must reproduce the main GT_all's stratum sizes.

Usage: python3 alwaysfail_sample.py MERGED_DIR MAIN_GTALL_DIR OUT_JSON [--n-flip 25] [--n-noflip 7] [--seed 20261203]
"""
import argparse
import collections
import json
import os
import random
import time

FLIP_LO, FLIP_HI = 0.25, 0.75  # as in credit/reeval_all.py and analysis/compare_credit.py


def gt3_flip(reeval16):
    agg = collections.defaultdict(list)
    for l in open(os.path.join(reeval16, 'branches.jsonl')):
        r = json.loads(l)
        agg[(r['idx'], r['t'], r['cand'])].append(r['won'])
    flip = collections.defaultdict(bool)
    for p in json.load(open(os.path.join(reeval16, 'plan.json'))):
        s = {c: sum(v) / len(v) for c in p['cands'] for v in [agg[(p['idx'], p['t'], c)]] if v}
        alts = [v for c, v in s.items() if c != p['orig']]
        flip[(p['idx'], p['k'])] |= s.get(p['orig'], 1.0) <= FLIP_LO and max(alts, default=0) >= FLIP_HI
    return flip


def main(a):
    kind = {(p['idx'], p['k']): p['kind'] for p in json.load(open(os.path.join(a.merged, 'branch_full', 'plan.json')))}
    flip = gt3_flip(os.path.join(a.merged, 'reeval16'))
    main_meta = json.load(open(os.path.join(a.main_gtall, 'sample.json')))
    all_sizes = {'flip': sum(flip.values()), 'noflip': sum(not f for f in flip.values())}
    assert all_sizes == main_meta['strata_sizes'], (all_sizes, main_meta['strata_sizes'])
    in_main = {tuple(k) for v in main_meta['picked'].values() for k in v}
    pop = sorted(k for k, v in kind.items() if v == 'fail' and k in flip and k not in in_main)
    strata = {'flip': [k for k in pop if flip[k]], 'noflip': [k for k in pop if not flip[k]]}
    rng = random.Random(a.seed)
    picked = {'flip': sorted(rng.sample(strata['flip'], a.n_flip)),
              'noflip': sorted(rng.sample(strata['noflip'], a.n_noflip)), 'success': []}
    out = {'population': 'failed runs of always-fail tasks (0/4 won, solvable goal) not in the main GT_all sample',
           'strata': 'flip / no flip under GT_3 (reeval16)', 'sample_seed': a.seed,
           'strata_sizes': {s: len(v) for s, v in strata.items()},
           'picked': {s: [list(k) for k in v] for s, v in picked.items()},
           'excluded_main_gtall_runs': sorted(list(k) for k in in_main if kind.get(k) == 'fail'),
           'drawn_at': time.strftime('%Y-%m-%d %H:%M:%S %Z')}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, 'w'), indent=1)
    print('always-fail runs %d (in main GT_all %d), population %d: %s; picked %s -> %s' % (
        sum(v == 'fail' for v in kind.values()), len(out['excluded_main_gtall_runs']), len(pop), out['strata_sizes'],
        {s: len(v) for s, v in picked.items()}, a.out))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('merged')
    p.add_argument('main_gtall')
    p.add_argument('out')
    p.add_argument('--n-flip', type=int, default=25)
    p.add_argument('--n-noflip', type=int, default=7)
    p.add_argument('--seed', type=int, default=20261203)
    main(p.parse_args())
