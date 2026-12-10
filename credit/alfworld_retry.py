"""ALFWorld policy with format retry, for the model-size study (untrained Qwen2.5-Instruct 1.5B / 7B / 32B; decided
2026-12-08, results/matched_cost/PLAN.md). Untrained models often write text that does not parse to an admissible
action (7B: 61% of steps; 1.5B: 17%), which wastes the step. Here the policy samples again when the output does not
parse, with a new seed derived from the step's seed, up to RETRIES more times; if every attempt fails the last one is
kept (as before: the environment answers 'Nothing happens.'). Every attempt is an LLM call; the step records
'attempts'. The ground truth and all methods use this same policy.

Runs Codex's credit/alfworld_pilot.py (read-only) with its act() replaced and pool workers recycled every 2 tasks (as
alfworld_pilot_lowtmp.py: fast_downward keeps a library copy per loaded game).
  python3 alfworld_retry.py --alf-code DIR pilot ARGS...    (ARGS: alfworld_pilot.py's)

Formal ground truth and replay (Codex's credit/alfworld_formal.py, read-only, with the same retry policy). Every
draw's 'calls' counts every attempt: 'policy_steps' keeps the step count and 'retries' the extra attempts.
  python3 alfworld_retry.py --alf-code DIR sample --source PILOT_DIR --out DIR --n-mixed N [--n-fail M]
  python3 alfworld_retry.py --alf-code DIR run ARGS...      (ARGS: alfworld_formal.py run's)
  python3 alfworld_retry.py --alf-code DIR topup ARGS...    (ARGS: alfworld_topup.py's, without --alf-code)
The sample is stratified: N failed runs of mixed games (1-3 of 4 episodes failed) and M of always-fail games (4 of 4),
one run per game, drawn with the same seed rule as alfworld_formal.py sample; sample.json records each run's stratum.
"""
import argparse
import multiprocessing
from pathlib import Path
import sys

RETRIES = 4
EXTRA = [0]  # extra attempts in this process since the last reset (pool workers run one draw at a time)


def install(code):
    sys.path.insert(0, str(Path(code) / 'credit'))
    import alfworld_pilot as ap
    from policy_client import stable_seed
    single = ap.act

    def act(ep, args, seed):
        for i in range(RETRIES + 1):
            step = single(ep, args, seed if i == 0 else stable_seed(seed, 'retry', i))
            if step['valid']:
                break
        step['attempts'] = i + 1
        EXTRA[0] += i
        return step

    ap.act = act
    pool = multiprocessing.Pool
    ap.Pool = lambda processes=None, *a, maxtasksperchild=None, **k: pool(processes, *a, maxtasksperchild=2, **k)
    return ap


def pilot(ap, argv):
    p = argparse.ArgumentParser()  # alfworld_pilot.py's arguments
    p.add_argument('--model', required=True)
    p.add_argument('--revision', required=True)
    p.add_argument('--base-url', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--temperature', type=float, default=1.0)
    p.add_argument('--max-tokens', type=int, default=512)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--games', type=int, default=100)
    p.add_argument('--repeats', type=int, default=4)
    p.add_argument('--workers', type=int, default=16)
    ap.main(p.parse_args(argv))


def install_formal(code):
    """alfworld_formal with the retry policy: its value draws call the retrying act (it imported act by name), the
    alternative draws go through alfworld_pilot.continuation (which looks act up at call time), and every draw adds
    its extra attempts to 'calls'."""
    install(code)
    import alfworld_pilot as ap
    import alfworld_formal as af
    af.act = ap.act

    def counted(draw):
        def f(*a, **k):
            EXTRA[0] = 0
            d = draw(*a, **k)
            d.update(policy_steps=d['calls'], retries=EXTRA[0], calls=d['calls'] + EXTRA[0])
            return d
        return f

    af.value_draw, af.alt_draw = counted(af.value_draw), counted(af.alt_draw)
    return af


def sample(af, argv):
    import hashlib
    import json
    import random
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--n-mixed', type=int, required=True)
    p.add_argument('--n-fail', type=int, default=0)
    p.add_argument('--exclude-games', default='')
    a = p.parse_args(argv)
    rows = af.load_rows(a.source)
    by_game = {}
    for r in rows.values():
        by_game.setdefault(r['idx'], []).append(r)
    excluded = sorted(int(x) for x in a.exclude_games.split(',') if x)
    full = {i: rs for i, rs in by_game.items() if len(rs) == 4 and i not in excluded}
    kinds = {'mixed': sorted(i for i, rs in full.items() if 1 <= sum(not r['won'] for r in rs) <= 3),
             'fail': sorted(i for i, rs in full.items() if all(not r['won'] for r in rs))}
    picked, stratum = [], {}
    for kind, n in (('mixed', a.n_mixed), ('fail', a.n_fail)):
        rng = random.Random('%d-%s' % (af.SAMPLE_SEED, kind))
        games = sorted(rng.sample(kinds[kind], min(n, len(kinds[kind]))))
        for i in games:
            k = af.key(rng.choice(sorted((r for r in by_game[i] if not r['won']), key=af.key)))
            picked.append(k)
            stratum[k] = kind
    manifest = json.loads((a.source / 'manifest.json').read_text())
    out = dict(source=str(a.source), policy=manifest['model'], revision=manifest.get('revision'),
               seed=af.SAMPLE_SEED, retries=RETRIES, games={k: len(v) for k, v in kinds.items()},
               excluded_games=excluded, runs=picked, stratum=stratum, steps={k: len(rows[k]['steps']) for k in picked},
               gt_value_draws=af.GT_V, method_value_draws=af.M_V, cap=af.CAP, lost=af.LOST, window=af.WINDOW)
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / 'sample.json'
    if path.exists():
        raise SystemExit('%s exists; the sample is fixed' % path)
    path.write_text(json.dumps(out, indent=1) + '\n')
    print('%d runs (%s) from %s games; sha256 %s' % (
        len(picked), {k: sum(v == k for v in stratum.values()) for k in kinds}, out['games'],
        hashlib.sha256(path.read_bytes()).hexdigest()))


def run(af, argv):
    p = argparse.ArgumentParser()  # alfworld_formal.py run's arguments
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--base-url', required=True)
    p.add_argument('--shard', default='0/1')
    p.add_argument('--workers', type=int, default=32)
    p.add_argument('--threads', type=int, default=3)
    af.cmd_run(p.parse_args(argv))


def topup(argv):
    import alfworld_topup
    p = argparse.ArgumentParser()  # alfworld_topup.py's arguments; --alf-code is ours
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--base-url', required=True)
    p.add_argument('--shard', default='0/1')
    p.add_argument('--workers', type=int, default=32)
    p.add_argument('--threads', type=int, default=3)
    p.add_argument('--max-k', type=int, default=10)
    a = p.parse_args(argv)
    a.alf_code = Path(sys.argv[2])
    alfworld_topup.main(a)


if __name__ == '__main__':
    modes = ('pilot', 'sample', 'run', 'topup')
    if len(sys.argv) < 4 or sys.argv[1] != '--alf-code' or sys.argv[3] not in modes:
        sys.exit(__doc__)
    mode, code, rest = sys.argv[3], sys.argv[2], sys.argv[4:]
    if mode == 'pilot':
        pilot(install(code), rest)
    else:
        af = install_formal(code)
        {'sample': lambda: sample(af, rest), 'run': lambda: run(af, rest), 'topup': lambda: topup(rest)}[mode]()
