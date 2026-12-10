"""Report on credit/alfworld_value_curve.py output: does a failed run have a sharp decisive step?

Per run: the curve of wins out of N at each state s_0 .. s_{T-1} (V(s_T) = 0, the run failed), the largest one-step
drop V(s_{t-1}) - V(s_t) (caused by the logged action at step t), the earliest cliff (V(s_{t-1}) >= 0.75 and
V(s_t) <= 0.25), the point of no return (first step after which V stays <= 0.25) and how many states are uncertain
(0.25 < V < 0.75), and the earliest persistent cliff (V(s_{t-1}) >= 0.75 and the mean of V(s_t) .. V(s_{t+4}) <= 0.25:
the run stays lost, so a one-state dip does not count), and the largest smoothed drop: mean V over the 5 states before
step t minus mean V over the 5 states from step t on. Split-half check: the N draws of every state are split at random into two halves (independently
per state, 2000 splits); how often both halves find a cliff, and the same earliest cliff.

Usage: python3 alfworld_value_curve_report.py VALUE_CURVE_DIR [VALUE_CURVE_DIR ...]
"""
import collections
import json
import random
import sys
from pathlib import Path


def curve(path):
    by_t = collections.defaultdict(list)
    for line in path.read_text().splitlines():
        d = json.loads(line)
        by_t[d['t']].append(d)
    return by_t


def earliest_cliff(v):
    """v: list of rates for s_0..s_T (last = 0). 1-based step of the earliest cliff, or None."""
    return next((t for t in range(1, len(v)) if v[t - 1] >= 0.75 and v[t] <= 0.25), None)


def persistent_cliff(v, w=5):
    return next((t for t in range(1, len(v)) if v[t - 1] >= 0.75 and sum(v[t:t + w]) / len(v[t:t + w]) <= 0.25), None)


def smoothed_drop(v, w=5):
    best = max((sum(v[max(0, t - w):t]) / len(v[max(0, t - w):t]) - sum(v[t:t + w]) / len(v[t:t + w]), t)
               for t in range(1, len(v)))
    return best


def no_return(v):
    t = len(v) - 1
    while t > 0 and v[t - 1] <= 0.25:
        t -= 1
    return t if t < len(v) - 1 or v[-1] <= 0.25 else None


def report(d, rng):
    d = Path(d)
    man = json.loads((d / 'curve_manifest.json').read_text())
    src = Path(man['source'])
    summ = src / 'pilot_summary.json'
    head = json.loads(summ.read_text()) if summ.exists() else {}
    print('=' * 100)
    print('%s: policy %s, %d draws per state; pilot success %s' % (
        d, man['policy'], man['draws'], ('%.1f%% of %d' % (100 * head['success_rate'], head['n'])) if head else '?'))
    print('=' * 100)
    rows = []
    for r in man['runs']:
        p = d / ('%s.jsonl' % r['key'])
        if not p.exists():
            print('%s (%s): no draws yet' % (r['key'], r['kind']))
            continue
        by_t = curve(p)
        T = r['steps']
        complete = all(len(by_t[t]) >= man['draws'] for t in range(T))
        wins = [sum(x['won'] for x in by_t[t]) for t in range(T)]
        n = [len(by_t[t]) for t in range(T)]
        v = [w / k if k else float('nan') for w, k in zip(wins, n)] + [0.0]
        drops = [(v[t - 1] - v[t], t) for t in range(1, T + 1) if n[t - 1] and (t == T or n[t])]
        big, at = max(drops) if drops else (float('nan'), None)
        cliff = earliest_cliff(v) if complete else None
        nr = no_return(v) if complete else None
        pc = persistent_cliff(v) if complete else None
        sd, sd_at = smoothed_drop(v) if complete else (float('nan'), None)
        unsure = sum(0.25 < x < 0.75 for x in v[:-1])
        both = same = both_p = same_p = 0
        if complete:
            for _ in range(2000):
                halves = ([], [])
                for t in range(T):
                    w = [x['won'] for x in by_t[t]][:man['draws']]
                    rng.shuffle(w)
                    h = len(w) // 2
                    halves[0].append(sum(w[:h]) / h)
                    halves[1].append(sum(w[h:]) / (len(w) - h))
                a, b = earliest_cliff(halves[0] + [0.0]), earliest_cliff(halves[1] + [0.0])
                both += a is not None and b is not None
                same += a is not None and a == b
                a, b = persistent_cliff(halves[0] + [0.0]), persistent_cliff(halves[1] + [0.0])
                both_p += a is not None and b is not None
                same_p += a is not None and a == b
        print('%s %-5s %s steps, %s' % (r['key'], r['kind'], T, 'complete' if complete else
                                         '%d of %d draws' % (sum(n), T * man['draws'])))
        print('   wins/%d by state: %s' % (man['draws'], ' '.join(str(w) if k == man['draws'] else '%d/%d' % (w, k)
                                                              for w, k in zip(wins, n))))
        print('   largest one-step drop %.2f at step %s; smoothed drop %.2f at step %s; earliest cliff %s; persistent '
              'cliff %s; point of no return %s; uncertain states %d/%d' % (big, at, sd, sd_at, cliff, pc, nr, unsure, T))
        if complete:
            print('   split halves: both find a cliff %.0f%%, same earliest cliff %.0f%%; persistent: both %.0f%%, same %.0f%%'
                  % (both / 20, same / 20, both_p / 20, same_p / 20))
        rows.append(dict(key=r['key'], kind=r['kind'], complete=complete, cliff=cliff, no_return=nr, drop=big,
                         unsure=unsure, T=T, both=both / 2000, same=same / 2000, pc=pc, same_p=same_p / 2000,
                         sd=sd))
    done = [x for x in rows if x['complete']]
    if done:
        print('-' * 100)
        for kd in ('fail', 'mixed'):
            ks = [x for x in done if x['kind'] == kd]
            if ks:
                print('%-5s complete runs %d: with a cliff %d, with a persistent cliff %d (at steps %s); median largest '
                      'drop %.2f, smoothed drops %s; uncertain states %.0f%%; split halves agree on the earliest cliff %.0f%%, on the '
                      'persistent cliff %.0f%% (mean)'
                      % (kd, len(ks), sum(x['cliff'] is not None for x in ks), sum(x['pc'] is not None for x in ks),
                         [x['pc'] for x in ks if x['pc'] is not None], sorted(x['drop'] for x in ks)[len(ks) // 2],
                         ' '.join('%.2f' % x['sd'] for x in ks),
                         100 * sum(x['unsure'] / x['T'] for x in ks) / len(ks),
                         100 * sum(x['same'] for x in ks) / len(ks), 100 * sum(x['same_p'] for x in ks) / len(ks)))
    return rows


if __name__ == '__main__':
    rng = random.Random(0)
    for d in sys.argv[1:]:
        report(d, rng)
