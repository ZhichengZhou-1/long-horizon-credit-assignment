"""Step texts of the logged episodes AND of every replay continuation, for a RUDDER-style baseline
trained on (much) more data. Each continuation is a full trajectory: the source prefix
a_0..a_{t-1}, the candidate action at t, then the policy's continuation, with its final score.

Continuations only store their actions, so each one is replayed to get the pages the agent saw
(exact, see checks/); the replayed final score is checked against the logged one.
Steps are deduplicated (prefix steps repeat across the branches of a trajectory):
  OUT.texts.jsonl  one unique step per line {instruction, obs, action}; input of step_features.py
  OUT.seqs.jsonl   one trajectory per line {src, idx, k, t, cand, reward, won, steps: [text line numbers]}
                   src is the episodes dir name for logged episodes, 'branch' for continuations

Usage: python dump_branch_steps.py --out OUT --episodes EP.jsonl [...] --branches BRANCHES.jsonl:EP.jsonl [...]
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from agent import extract_task  # noqa: E402
from webshop_env import make_env  # noqa: E402

_env = None


def _init():
    global _env
    _env = make_env()


def replay(job):
    """job = (i, goal idx, actions) -> (i, [(instruction, obs, action)], final score)."""
    i, idx, actions = job
    obs, _ = _env.reset(session=idx)
    instruction = extract_task(obs)
    steps, reward = [], 0.0
    for a in actions:
        steps.append((instruction, obs, a))
        obs, reward, done, _ = _env.step(a)
        if done:
            break
    return i, steps, reward


def jobs(args):
    """Logged episodes, then continuations, as (meta, replay job)."""
    seen = set()
    for path in args.episodes:
        src = os.path.basename(os.path.dirname(path))
        for line in open(path):
            e = json.loads(line)
            if (src, e['idx'], e['k']) in seen:
                continue
            seen.add((src, e['idx'], e['k']))
            meta = {'src': src, 'idx': e['idx'], 'k': e['k'], 't': None, 'cand': None,
                    'reward': e['reward'], 'won': e['won']}
            yield meta, [s['action'] for s in e['steps']]
    for spec in args.branches:
        branches, episodes = spec.split(':')
        src = {(e['idx'], e['k']): e for e in map(json.loads, open(episodes))}
        for line in open(branches):
            r = json.loads(line)
            prefix = [s['action'] for s in src[(r['idx'], r['k'])]['steps'][:r['t']]]
            meta = {'src': 'branch', 'idx': r['idx'], 'k': r['k'], 't': r['t'], 'cand': r['cand'],
                    'reward': r['reward'], 'won': r['won']}
            yield meta, prefix + [r['cand']] + r['cont_actions']


def main(args):
    metas = []

    def numbered():
        for i, (meta, actions) in enumerate(jobs(args)):
            metas.append(meta)
            yield i, meta['idx'], actions

    ids, n_text, n_bad = {}, 0, 0
    with mp.Pool(args.workers, initializer=_init) as pool, \
            open(args.out + '.texts.jsonl', 'w') as tf, open(args.out + '.seqs.jsonl', 'w') as sf:
        for n, (i, steps, reward) in enumerate(pool.imap(replay, numbered(), chunksize=16)):
            meta = metas[i]
            seq = []
            for instruction, obs, action in steps:
                key = hashlib.sha1(json.dumps([instruction, obs, action]).encode()).digest()
                if key not in ids:
                    ids[key] = n_text
                    tf.write(json.dumps({'instruction': instruction, 'obs': obs, 'action': action}) + '\n')
                    n_text += 1
                seq.append(ids[key])
            n_bad += abs(reward - meta['reward']) > 1e-6
            sf.write(json.dumps({**meta, 'steps': seq}) + '\n')
            if (n + 1) % 5000 == 0:
                print(f'{n + 1} trajectories, {n_text} unique steps, reward mismatches {n_bad}', flush=True)
    print(f'{len(metas)} trajectories, {n_text} unique steps, final-score mismatches: {n_bad}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--episodes', nargs='+', default=[])
    p.add_argument('--branches', nargs='+', default=[], help='BRANCHES.jsonl:SOURCE_EPISODES.jsonl')
    p.add_argument('--workers', type=int, default=8)
    main(p.parse_args())
