"""Agent Q-style candidates: alternatives proposed by the policy itself instead of every admissible action.

Agent Q (Putta et al., 2024) compares sibling actions at the same state, where the siblings are actions the
policy proposes. For each decision point of the given ground-truth plans this script
  - restores s_t and samples --k actions from the policy (temperature --temperature, seeds
    stable_seed(seed, 'agentq', idx, t, j)) at click steps; search steps are not sampled again, because the
    first replay pass already holds --search-samples policy-written queries there (replay and the Agent Q-style
    baseline use the same candidates at search steps);
  - writes proposals.jsonl (one row per point: the sampled responses' actions, valid flags);
  - runs M=--m continuations (branch_llm.run_branches, seed --branch-seed = the first pass's 0) for proposed
    click actions that the first pass did not try (it capped candidates at 12), so that every proposed action
    has a Q estimate made the same way as the first pass. branches.jsonl has branch_llm.py's format.
The Q estimates of the other proposed actions are the first pass's own rows (no new rollouts).
A cut-off run resumes (proposals are kept, finished branches skipped). --shard i/n splits the points.

Usage (vLLM server running): python policy_proposals.py --model M --source EPISODES --first BRANCH_FULL_DIR
    --plans GT_PLAN.json [GT_PLAN2.json ...] --k 8 --out DIR [--shard 0/4]
"""
import argparse
import concurrent.futures as cf
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from agent import project  # noqa: E402
from branch_llm import Branch, load_done, restore, run_branches  # noqa: E402
from rollout import call_llm, stable_seed  # noqa: E402
from webshop_env import make_env  # noqa: E402


def main(args):
    os.makedirs(args.out, exist_ok=True)
    src = {(e['idx'], e['k']): e for e in map(json.loads, open(args.source))}
    first = {(p['idx'], p['t']): p for p in json.load(open(os.path.join(args.first, 'plan.json')))}
    points = sorted({(p['idx'], p['k'], p['t']) for path in args.plans for p in json.load(open(path))
                     if p['kind'] != 'success'})
    i, n = map(int, args.shard.split('/'))
    points = [x for j, x in enumerate(points) if j % n == i]
    env = make_env()

    prop_path = os.path.join(args.out, 'proposals.jsonl')
    have = {}
    if os.path.exists(prop_path):
        for l in open(prop_path):
            if l.strip().endswith('}'):
                r = json.loads(l)
                have[(r['idx'], r['k'], r['t'])] = r
    todo = []
    for key in points:
        if key in have:
            continue
        idx, k, t = key
        state, _, ok = restore(env, src[(idx, k)], t)
        avail = env.get_available_actions()
        todo.append((key, ok, avail['has_search_bar'], state.prompt(avail)))
    jobs = [(key, prompt, stable_seed(args.seed, 'agentq', key[0], key[2], j))
            for key, ok, search, prompt in todo if not search for j in range(args.k)]
    with cf.ThreadPoolExecutor(max_workers=args.batch) as pool:
        outs = list(pool.map(lambda x: call_llm(args, x[1], x[2]), jobs))
    sampled = {}
    for (key, _, _), out in zip(jobs, outs):
        a, valid = project(out['text'])
        sampled.setdefault(key, []).append({'action': a, 'valid': bool(valid), 'finish': out['finish']})
    with open(prop_path, 'a') as f:
        for key, ok, search, _ in todo:
            row = {'idx': key[0], 'k': key[1], 't': key[2], 'state_ok': ok, 'search_step': search,
                   'samples': sampled.get(key, [])}
            f.write(json.dumps(row) + '\n')
            have[key] = row
    print(f'{len(points)} points ({sum(r["search_step"] for r in have.values())} search steps), '
          f'{len(jobs)} new proposal calls; restore ok {sum(r["state_ok"] for r in have.values())}/{len(have)}', flush=True)

    # proposed click actions the first pass did not try -> M continuations with the first pass's seed
    new = []
    for key in points:
        r = have[key]
        if r['search_step']:
            continue
        tried = set(first[(key[0], key[2])]['cands'])
        for s in r['samples']:
            if s['valid'] and s['action'] not in tried and (key, s['action']) not in new:
                new.append((key, s['action']))
    out_file = os.path.join(args.out, 'branches.jsonl')
    done = load_done(out_file)
    branches = [Branch(src[(key[0], key[1])], key[2], a, m) for key, a in new for m in range(args.m)
                if (key[0], key[1], key[2], a, m) not in done]
    print(f'{len(new)} proposed actions not tried by the first pass -> {len(branches)} branches to run '
          f'({len(done)} already done)', flush=True)
    args.seed = args.branch_seed  # run_branches seeds with args.seed, as the first pass did
    with open(out_file, 'a') as f:
        wall = run_branches(args, env.server, branches, f)
    rows = [json.loads(l) for l in open(out_file)]
    summary = {'model': args.model, 'temperature': args.temperature, 'k': args.k, 'm': args.m,
               'proposal_seed': args.proposal_seed, 'branch_seed': args.branch_seed, 'shard': args.shard,
               'points': len(points), 'proposal_calls': len(jobs), 'new_pairs': len(new), 'branches': len(rows),
               'state_ok_branches': sum(r['state_ok'] for r in rows),
               'llm_calls': sum(r['llm_calls'] for r in rows) + len(jobs), 'wall_s_last_session': round(wall, 1)}
    json.dump(summary, open(os.path.join(args.out, 'summary.json'), 'w'), indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--base-url', default='http://127.0.0.1:8000/v1')
    p.add_argument('--source', required=True, help='episodes.jsonl of the policy')
    p.add_argument('--first', required=True, help='first replay pass (branch_llm.py output)')
    p.add_argument('--plans', nargs='+', required=True, help='ground-truth plan.json files: their points are used')
    p.add_argument('--k', type=int, default=8, help='policy samples per click step')
    p.add_argument('--m', type=int, default=4, help='continuations per new (t, a), as in the first pass')
    p.add_argument('--seed', dest='proposal_seed', type=int, default=0)
    p.add_argument('--branch-seed', type=int, default=0, help="the first pass's seed")
    p.add_argument('--temperature', type=float, default=1.0)
    p.add_argument('--max-tokens', type=int, default=512)
    p.add_argument('--batch', type=int, default=96)
    p.add_argument('--lenient-action', action='store_true')
    p.add_argument('--shard', default='0/1')
    p.add_argument('--out', required=True)
    a = p.parse_args()
    a.seed = a.proposal_seed  # stable_seed(args.seed, ...) for the proposals
    main(a)
