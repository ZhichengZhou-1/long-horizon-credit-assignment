"""Candidate pool for the blind human annotation (stdlib only; runs with python3.6+).

Lists the failed runs the replay study used (one failed run per goal, unsolvable goals skipped),
which of them reeval_all sampled (strata flip / noflip, plus the success controls), and which it did
not. The GT_3 stratum (reeval16: flip step yes / no) of every failed run is recorded so the later
analysis can weight by it; the annotators never see any of this.

Usage: python3 select_pool.py MERGED_RUN_DIR REEVAL_ALL_DIR OUT.json
  MERGED_RUN_DIR  .../lhca-runs/merged_0_99+100_349+350_599 (branch_full/, reeval16/, goal_ceiling.txt)
  REEVAL_ALL_DIR  .../lhca-runs/reeval_all (sample.json)
"""
import collections
import json
import os
import sys

FLIP_LO, FLIP_HI = 0.25, 0.75  # as in credit/reeval_all.py and analysis/compare_credit.py


def gt3_strata(reeval):
    """Same rule as credit/reeval_all.strata(): {(idx, k): has a flip step under reeval16}."""
    agg = collections.defaultdict(list)
    for line in open(os.path.join(reeval, 'branches.jsonl')):
        r = json.loads(line)
        agg[(r['idx'], r['t'], r['cand'])].append(r['won'])
    flip = collections.defaultdict(bool)
    for p in json.load(open(os.path.join(reeval, 'plan.json'))):
        s = {}
        for c in p['cands']:
            v = agg[(p['idx'], p['t'], c)]
            if v:
                s[c] = sum(v) / len(v)
        alts = [v for c, v in s.items() if c != p['orig']]
        flip[(p['idx'], p['k'])] |= s.get(p['orig'], 1.0) <= FLIP_LO and max(alts or [0]) >= FLIP_HI
    return flip


def main(merged, reeval_all, out):
    kind = collections.OrderedDict()
    for p in json.load(open(os.path.join(merged, 'branch_full', 'plan.json'))):
        kind.setdefault((p['idx'], p['k']), p['kind'])
    ceiling = {}
    for line in open(os.path.join(merged, 'goal_ceiling.txt')):
        if line.startswith('idx'):
            ceiling[int(line.split()[1])] = float(line.split()[2].split('=')[1])
    failed = [key for key, kd in kind.items() if kd != 'success']
    solvable = [key for key in failed if ceiling.get(key[0], 1.0) == 1.0]
    gt3 = gt3_strata(os.path.join(merged, 'reeval16'))
    picked = json.load(open(os.path.join(reeval_all, 'sample.json')))['picked']
    sampled = {tuple(x) for v in picked.values() for x in v}
    unsampled = sorted(key for key in solvable if key not in sampled)
    pool = {
        'source_episodes': os.path.join(merged, 'gigpo_eval', 'gigpo7b_t1.0', 'episodes.jsonl'),
        'sampled': picked,  # reeval_all sample: flip 30, noflip 10, success 8 (keys [idx, k])
        'unsampled_failed': [[i, k, 'flip' if gt3[(i, k)] else 'noflip'] for i, k in unsampled],
        'counts': {
            'failed_runs': len(failed), 'solvable_failed_runs': len(solvable),
            'gt3_flip': sum(gt3[key] for key in solvable), 'gt3_noflip': sum(not gt3[key] for key in solvable),
            'sampled': {s: len(v) for s, v in picked.items()}, 'unsampled_failed': len(unsampled),
            'unsampled_gt3_flip': sum(gt3[key] for key in unsampled),
        },
    }
    # the sample must be a subset of the solvable failed runs (+ success controls)
    assert all(tuple(x) in solvable for s in ('flip', 'noflip') for x in picked[s])
    assert all(kind[tuple(x)] == 'success' for x in picked['success'])
    json.dump(pool, open(out, 'w'), indent=1)
    print(json.dumps(pool['counts']))


if __name__ == '__main__':
    main(*sys.argv[1:4])
