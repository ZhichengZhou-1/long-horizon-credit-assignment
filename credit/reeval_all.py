"""Independent ground truth on a subsample: every candidate at every step, fresh seed.

reeval.py re-estimates only the three candidates the first replay pass picked at each step (original,
best Q_hat, best success rate), so a good alternative that failed its first M=4 tries never enters the
ground truth and replay is partly graded by its own choices. Here a random subsample of the failed runs
(drawn separately from runs with and without a flip under reeval16, plus the success controls) gets,
at every step:
  - every candidate of the first run, plus the admissible clicks the first run left out (--max-cands cap)
  - at search steps, --new-queries more queries sampled from the policy with the new seed
  - M continuations each with a seed (--seed) used by neither the first run (0) nor reeval16 (1)
Output has the layout of branch_llm.py (plan.json, branches.jsonl, q_table.json, summary.json);
plan.json marks the candidates the first run did not try ('new_cands'). A cut-off run resumes: the
plan is reused and finished branches are skipped.

Usage (vLLM server running): python reeval_all.py --model M --run BRANCH_FULL --reeval REEVAL16
    --source EPISODES --ceiling goal_ceiling.txt --n-flip 30 --n-noflip 10 --m 16 --seed 2 --out OUT
"""
import argparse
import collections
import concurrent.futures as cf
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from agent import project  # noqa: E402
from branch_llm import Branch, load_ceiling, q_table, restore, run_branches  # noqa: E402
from rollout import call_llm, stable_seed  # noqa: E402
from webshop_env import make_env  # noqa: E402

FLIP_LO, FLIP_HI = 0.25, 0.75  # as in analysis/compare_credit.py


def strata(reeval):
    """Failed runs re-estimated by reeval.py -> (runs with a flip step, runs without)."""
    agg = collections.defaultdict(list)
    for l in open(os.path.join(reeval, 'branches.jsonl')):
        r = json.loads(l)
        agg[(r['idx'], r['t'], r['cand'])].append(r['won'])
    flip = collections.defaultdict(bool)
    for p in json.load(open(os.path.join(reeval, 'plan.json'))):
        s = {c: sum(v) / len(v) for c in p['cands'] for v in [agg[(p['idx'], p['t'], c)]] if v}
        alts = [v for c, v in s.items() if c != p['orig']]
        flip[(p['idx'], p['k'])] |= s.get(p['orig'], 1.0) <= FLIP_LO and max(alts, default=0) >= FLIP_HI
    return sorted(k for k, f in flip.items() if f), sorted(k for k, f in flip.items() if not f)


def make_plan(args, env, src):
    first = collections.defaultdict(list)
    for p in json.load(open(os.path.join(args.run, 'plan.json'))):
        first[(p['idx'], p['k'])].append(p)
    with_flip, no_flip = strata(args.reeval)
    sizes = {'flip': len(with_flip), 'noflip': len(no_flip)}
    if args.sample:  # a fixed sample drawn beforehand (e.g. analysis/alwaysfail_sample.py), with its own population
        fixed = json.load(open(args.sample))
        picked = {s: [tuple(k) for k in fixed['picked'].get(s, [])] for s in ('flip', 'noflip', 'success')}
        assert set(picked['flip']) <= set(with_flip) and set(picked['noflip']) <= set(no_flip), 'sample strata disagree'
        sizes = fixed['strata_sizes']
    else:
        rng = random.Random(args.sample_seed)
        picked = {'flip': rng.sample(with_flip, min(args.n_flip, len(with_flip))),
                  'noflip': rng.sample(no_flip, min(args.n_noflip, len(no_flip))),
                  'success': [k for k, ps in sorted(first.items()) if ps[0]['kind'] == 'success'][:args.n_success]}
    plan, search_points = [], []
    for stratum, keys in picked.items():
        for key in sorted(keys):
            for p in sorted(first[key], key=lambda p: p['t']):
                state, _, ok = restore(env, src[key], p['t'])
                avail = env.get_available_actions()
                point = {**{k: p[k] for k in ('idx', 'k', 'kind', 't', 'orig')}, 'stratum': stratum,
                         'state_ok': ok, 'cands': list(p['cands']), 'new_cands': []}
                if avail['has_search_bar']:
                    search_points.append((point, state.prompt(avail)))
                else:
                    for c in (f'click[{c}]' for c in avail['clickables'] if c != 'search'):
                        if c not in point['cands']:
                            point['cands'].append(c)
                            point['new_cands'].append(c)
                plan.append(point)
    jobs = [(p, prompt, stable_seed(args.seed, 'propose', p['idx'], p['t'], j))
            for p, prompt in search_points for j in range(args.new_queries)]
    with cf.ThreadPoolExecutor(max_workers=args.batch) as pool:
        outs = list(pool.map(lambda x: call_llm(args, x[1], x[2]), jobs))
    for (p, _, _), out in zip(jobs, outs):
        a, _ = project(out['text'])
        if a.startswith('search[') and a not in p['cands']:
            p['cands'].append(a)
            p['new_cands'].append(a)
    meta = {'sample_seed': fixed['sample_seed'] if args.sample else args.sample_seed, 'strata_sizes': sizes,
            'picked': {s: [list(k) for k in v] for s, v in picked.items()}, 'proposal_calls': len(jobs)}
    if args.sample:
        meta.update(sample_file=os.path.abspath(args.sample), population=fixed.get('population'))
    return plan, meta


def main(args):
    os.makedirs(args.out, exist_ok=True)
    src = {(e['idx'], e['k']): e for e in map(json.loads, open(args.source))}
    env = make_env()
    plan_path, meta_path = os.path.join(args.out, 'plan.json'), os.path.join(args.out, 'sample.json')
    if os.path.exists(plan_path):  # resume: same plan (the proposed queries are not re-sampled)
        plan, meta = json.load(open(plan_path)), json.load(open(meta_path))
    else:
        plan, meta = make_plan(args, env, src)
        if not args.plan_only:
            json.dump(plan, open(plan_path, 'w'), indent=1)
            json.dump(meta, open(meta_path, 'w'), indent=1)
    ceiling = load_ceiling(args.ceiling)
    assert all(ceiling.get(p['idx'], 1.0) == 1.0 for p in plan if p['kind'] != 'success'), 'unsolvable goal in sample'
    n_pairs = sum(len(p['cands']) for p in plan)
    print(f"{len({(p['idx'], p['k']) for p in plan})} runs {({s: len(v) for s, v in meta['picked'].items()})}, "
          f"{len(plan)} decision points, {n_pairs} (t, a) pairs ({sum(len(p['new_cands']) for p in plan)} not tried "
          f"by the first run), {n_pairs * args.m} branches (M={args.m}, seed={args.seed}); "
          f"restore ok at {sum(p['state_ok'] for p in plan)}/{len(plan)} points", flush=True)
    if args.plan_only or args.make_plan:
        return

    out_file = os.path.join(args.out, 'branches.jsonl')
    done = set()
    if os.path.exists(out_file):  # drop a line cut off by the job's time limit
        lines = open(out_file).read().split('\n')
        good = [l for l in lines if l.strip() and l.endswith('}')]
        open(out_file, 'w').write(''.join(l + '\n' for l in good))
        done = {(r['idx'], r['k'], r['t'], r['cand'], r['m']) for r in map(json.loads, good)}
    branches = [Branch(src[(p['idx'], p['k'])], p['t'], c, m) for p in plan for c in p['cands'] for m in range(args.m)
                if (p['idx'], p['k'], p['t'], c, m) not in done]
    print(f'{len(done)} branches already done, {len(branches)} to run', flush=True)
    with open(out_file, 'a') as out_f:
        wall = run_branches(args, env.server, branches, out_f)
    results = [json.loads(l) for l in open(out_file)]
    json.dump(q_table(plan, results), open(os.path.join(args.out, 'q_table.json'), 'w'), indent=1)
    summary = {'model': args.model, 'temperature': args.temperature, 'm': args.m, 'seed': args.seed,
               'source_run': args.run, **meta, 'decision_points': len(plan), 'pairs': n_pairs,
               'new_pairs': sum(len(p['new_cands']) for p in plan), 'branches': len(results),
               'state_ok_branches': sum(r['state_ok'] for r in results),
               'llm_calls': sum(r['llm_calls'] for r in results) + meta['proposal_calls'],
               'tokens': sum(r['tokens'] for r in results), 'wall_s_last_session': round(wall, 1)}
    json.dump(summary, open(os.path.join(args.out, 'summary.json'), 'w'), indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != 'picked'}, indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--base-url', default='http://127.0.0.1:8000/v1')
    p.add_argument('--run', required=True, help='branch_llm.py output (the first replay pass)')
    p.add_argument('--reeval', required=True, help='reeval.py output, only used to stratify the sample')
    p.add_argument('--source', required=True)
    p.add_argument('--ceiling', required=True)
    p.add_argument('--n-flip', type=int, default=30, help='failed runs with a flip step under the reeval')
    p.add_argument('--n-noflip', type=int, default=10, help='failed runs without one')
    p.add_argument('--n-success', type=int, default=8, help='success controls of the first run')
    p.add_argument('--sample-seed', type=int, default=0)
    p.add_argument('--sample', help='fixed sample file (picked runs + stratum sizes of its population) instead of '
                                    'drawing --n-flip / --n-noflip / --n-success; see analysis/alwaysfail_sample.py')
    p.add_argument('--new-queries', type=int, default=4, help='extra policy queries at each search step')
    p.add_argument('--m', type=int, default=16)
    p.add_argument('--seed', type=int, default=2, help='first run used 0, reeval16 used 1')
    p.add_argument('--temperature', type=float, default=1.0)
    p.add_argument('--max-tokens', type=int, default=512)
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--lenient-action', action='store_true')
    p.add_argument('--plan-only', action='store_true', help='print the size of the plan, save and run nothing')
    p.add_argument('--make-plan', action='store_true',
                   help='save plan.json / sample.json and stop (cluster/nexus/gtall_parts.py splits it across GPUs)')
    p.add_argument('--out', required=True)
    main(p.parse_args())
