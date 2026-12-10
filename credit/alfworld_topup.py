"""Extra method value passes (phase mv, passes 4..) for finished ALFWorld formal runs, so the VinePPO-style baseline
can get replay's own cost on every run (results/matched_cost/PLAN.md). Runs on a copy of the formal run directory and
uses credit/alfworld_formal.py read-only (same Run class, seeds and draw code as the original run).

  python3 alfworld_topup.py --alf-code DIR --source PILOT_DIR --out COPY_DIR --base-url URL [--max-k 8]
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
from multiprocessing import Pool
from pathlib import Path
import sys
import traceback


def replay_cost(draws):
    """Replay's policy calls on a run, as analysis/alfworld_formal_report.py counts them: its 2-draw value curve plus
    the alternative and logged-action draws (candidates are admissible actions, no proposal calls)."""
    return sum(d['calls'] for d in draws
               if (d['kind'] == 'v' and d['phase'] == 'mv' and d['rep'] < 2) or d['phase'] in ('ma', 'mc'))


def main(args):
    sys.path.insert(0, str(args.alf_code / 'credit'))
    import alfworld_formal as af
    sample = json.loads((args.out / 'sample.json').read_text())
    manifest = json.loads((args.source / 'manifest.json').read_text())
    for name in ('model', 'temperature', 'max_tokens', 'seed'):
        setattr(args, name, manifest[name])
    rows = af.load_rows(args.source)
    mine = [rows[k] for k in sample['runs'][int(args.shard.split('/')[0])::int(args.shard.split('/')[1])]]

    def one(pool, row):
        try:
            run = af.Run(args, pool, row)
            if not (run.dir / 'label.json').exists():
                raise RuntimeError('no label: the formal run is not finished')
            budget = replay_cost(run.draws.values())
            K = af.M_V
            while K < args.max_k:
                spent = sum(d['calls'] for d in run.draws.values()
                            if d['kind'] == 'v' and d['phase'] == 'mv' and d['rep'] < K)
                if spent >= budget:
                    break
                run.curve('mv', range(K + 1))
                K += 1
            print('%s: replay cost %d, mv passes %d' % (af.key(row), budget, K), flush=True)
        except Exception:
            print('FAILED %s\n%s' % (af.key(row), traceback.format_exc()[-3000:]), flush=True)

    # as in alfworld_formal.cmd_run: recycle env workers often (fast_downward keeps a library copy per game)
    with Pool(args.workers, maxtasksperchild=2) as pool, ThreadPoolExecutor(args.threads) as ex:
        list(ex.map(partial(one, pool), mine))
    print('topup shard %s done' % args.shard, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--alf-code', type=Path, required=True)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--base-url', required=True)
    p.add_argument('--shard', default='0/1')
    p.add_argument('--workers', type=int, default=32)
    p.add_argument('--threads', type=int, default=3)
    p.add_argument('--max-k', type=int, default=10)
    main(p.parse_args())
