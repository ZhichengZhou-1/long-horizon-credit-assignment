"""State-value curve V(s_t) along failed ALFWorld runs: is there a step where the run becomes hopeless?

For each selected failed run and each step t, N continuations from s_t in which the policy samples every action,
including the first (so V(s_{t+1}) is the value of the logged action at step t: the environment is deterministic and
the restored prompt is identical). A sharp decisive step shows as V(s_t) high and V(s_{t+1}) near zero.
Runs: failed runs of distinct games, alternating always-fail and mixed games (seeded). Resumable (one JSONL per run).

Usage: python3 alfworld_value_curve.py --source PILOT_DIR --out DIR --base-url URL [--runs 6] [--draws 8]
    [--shard i/n]
"""
import argparse
from collections import defaultdict
from functools import partial
import json
from multiprocessing import Pool
import os
from pathlib import Path
import random

from alfworld_env import restore
from alfworld_pilot import act, save
from policy_client import stable_seed


def value_draw(args, row, t, rep):
    ep = restore(row, t)
    try:
        calls = 0
        while not ep.done:
            step = act(ep, args, stable_seed(args.seed, 'vcurve', row['idx'], row['k'], t, rep, calls))
            ep.step(step['action'])
            calls += 1
        return dict(key=key(row), t=t, rep=rep, calls=calls, won=bool(ep.state.won))
    finally:
        ep.close()


def key(row):
    return '%03d-%d' % (row['idx'], row['k'])


def choose(source, n, seed):
    by_game = defaultdict(list)
    for p in sorted((source / 'episodes').glob('*.json')):
        r = json.loads(p.read_text())
        by_game[r['idx']].append(r)
    rng = random.Random(seed)
    kinds = {'fail': [], 'mixed': []}
    for idx in sorted(by_game):
        fails = [r for r in by_game[idx] if not r['won']]
        if fails:
            kinds['fail' if len(fails) == len(by_game[idx]) else 'mixed'].append(rng.choice(fails))
    for v in kinds.values():
        rng.shuffle(v)
    picked = []
    while len(picked) < n and (kinds['fail'] or kinds['mixed']):
        for kd in ('fail', 'mixed'):
            if kinds[kd] and len(picked) < n:
                r = kinds[kd].pop()
                r['kind'] = kd
                picked.append(r)
    return picked


def main(args):
    run = json.loads((args.source / 'manifest.json').read_text())
    for name in ('model', 'temperature', 'max_tokens', 'seed'):
        setattr(args, name, run[name])
    rows = choose(args.source, args.runs, args.sample_seed)
    args.out.mkdir(parents=True, exist_ok=True)
    spec = dict(source=str(args.source), policy=run['model'], draws=args.draws, sample_seed=args.sample_seed,
                runs=[dict(key=key(r), kind=r['kind'], game=r['game'], steps=len(r['steps'])) for r in rows])
    mpath = args.out / 'curve_manifest.json'
    if mpath.exists() and json.loads(mpath.read_text())['runs'][:len(rows)] != spec['runs']:
        raise ValueError('Output belongs to another sample')
    if not mpath.exists():  # array tasks may start together: private temp name, atomic rename
        tmp = mpath.with_name('%s.%d.tmp' % (mpath.name, os.getpid()))
        tmp.write_text(json.dumps(spec) + '\n')
        tmp.replace(mpath)
    i, n = map(int, args.shard.split('/'))
    mine = rows[i::n]
    done = defaultdict(set)
    for r in mine:
        p = args.out / ('%s.jsonl' % key(r))
        if p.exists():
            for line in p.read_text().splitlines():
                d = json.loads(line)
                done[d['key']].add((d['t'], d['rep']))
    work = [(r, t, rep) for r in mine for t in range(len(r['steps'])) for rep in range(args.draws)
            if (t, rep) not in done[key(r)]]
    print('shard %s: %d runs, %d draws to do' % (args.shard, len(mine), len(work)), flush=True)
    # fast_downward copies its 35 MB libdownward.so to $TMPDIR for every game it loads and the deleted copy stays
    # mapped until the process exits: recycle workers often or a node's /tmp fills up (seen with 20 tasks each).
    with Pool(args.workers, maxtasksperchild=2) as pool:
        for d in pool.imap_unordered(partial(_draw, args), work, chunksize=1):
            with open(args.out / ('%s.jsonl' % d['key']), 'a') as f:
                f.write(json.dumps(d) + '\n')
    print('shard %s done' % args.shard, flush=True)


def _draw(args, job):
    return value_draw(args, *job)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--base-url', required=True)
    p.add_argument('--runs', type=int, default=6)
    p.add_argument('--draws', type=int, default=8)
    p.add_argument('--sample-seed', type=int, default=7)
    p.add_argument('--shard', default='0/1')
    p.add_argument('--workers', type=int, default=24)
    main(p.parse_args())
