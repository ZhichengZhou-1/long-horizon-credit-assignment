"""Recover the pages the agent saw in logged WebShop episodes, for the blind human annotation.

Logged episodes keep only a hash of each page. For every (idx, k) in the pool this resets the task,
replays the logged actions and records, before each step, the page text and the admissible actions.
Every step is checked against the log:
  prompt_ok  the rebuilt agent prompt hashes to steps[t]['prompt_sha'] (same check as
             credit/branch_llm.restore: the page, the 2-step history and the action list are exact)
  obs_ok     the page after the action hashes to steps[t]['obs'] ('DONE' when the episode ended)
  reward_ok  the step's reward / done flag equal the logged ones
CPU only (WebShop env, no LLM). Run on a login node with the webshop env:
  source $C/lhca/env.sh && source $C/lhca/cluster/local_envs.sh
  LHCA_CREDIT_DIR=$C/lhca/credit $WS_PY restore_pages.py --pool pool.json --out restored.jsonl
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.environ.get('LHCA_CREDIT_DIR') or
                os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'credit'))
from agent import AgentState  # noqa: E402
from webshop_env import h, make_env  # noqa: E402


def page_parts(obs, task):
    """Raw observation -> its [SEP] parts after the instruction (what format_obs shows the agent)."""
    parts = obs.split(' [SEP] ')
    return parts[parts.index(task) + 1:] if task in parts else parts


def replay(env, ep):
    obs, _ = env.reset(session=ep['idx'])
    state = AgentState(obs)
    steps, reward, done = [], 0.0, False
    for s in ep['steps']:
        avail = env.get_available_actions()
        rec = {'t': s['t'], 'page': page_parts(obs, state.task), 'avail': avail,
               'prompt_ok': h(state.prompt(avail)) == s['prompt_sha'],
               **{f: s[f] for f in ('response', 'action', 'valid', 'parse', 'finish')}}
        obs, reward, done, _ = env.step(s['action'])
        rec['obs_ok'] = s['obs'] == ('DONE' if done else h(obs))
        rec['reward_ok'] = abs(reward - s['reward']) < 1e-9 and done == s['done']
        steps.append(rec)
        if done:
            break
        state.record(s['action'], obs)
    return {'idx': ep['idx'], 'k': ep['k'], 'instruction': ep['instruction'],
            'instruction_ok': state.task == ep['instruction'],
            'reward': ep['reward'], 'won': ep['won'], 'done': ep['done'], 'n_steps': ep['n_steps'],
            'replayed_reward': reward, 'replayed_done': done, 'steps': steps,
            'all_ok': (state.task == ep['instruction'] and len(steps) == ep['n_steps']
                       and all(r['prompt_ok'] and r['obs_ok'] and r['reward_ok'] for r in steps)
                       and abs(reward - ep['reward']) < 1e-9 and done == ep['done'])}


def main(args):
    pool = json.load(open(args.pool))
    keys = [tuple(x) for v in pool['sampled'].values() for x in v]
    keys += [(i, k) for i, k, _ in pool['unsampled_failed']]
    want = set(keys)
    eps = {}
    for line in open(args.source or pool['source_episodes']):
        e = json.loads(line)
        if (e['idx'], e['k']) in want:
            eps[(e['idx'], e['k'])] = e
    assert len(eps) == len(want), f'{len(want) - len(eps)} keys missing from the episodes file'
    t0 = time.time()
    env = make_env()
    print(f'env ready in {time.time() - t0:.0f}s, {len(keys)} episodes', flush=True)
    n_ok = n_steps = n_prompt = 0
    with open(args.out, 'w') as f:
        for key in keys:
            r = replay(env, eps[key])
            f.write(json.dumps(r) + '\n')
            n_ok += r['all_ok']
            n_steps += len(r['steps'])
            n_prompt += sum(s['prompt_ok'] for s in r['steps'])
            if not r['all_ok']:
                print(f'MISMATCH idx={key[0]} k={key[1]}', flush=True)
    print(f'{n_ok}/{len(keys)} episodes fully match the log; prompt_sha ok at {n_prompt}/{n_steps} steps; '
          f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--pool', required=True, help='select_pool.py output')
    p.add_argument('--source', help='episodes.jsonl (default: the path recorded in the pool)')
    p.add_argument('--out', required=True)
    main(p.parse_args())
