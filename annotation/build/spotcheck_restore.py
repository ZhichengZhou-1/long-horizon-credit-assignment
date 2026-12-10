"""Independent spot check of restored.jsonl with the project's own restore (credit/branch_llm.restore).

For each given (idx, k) and every step t: branch_llm.restore() resets the task and replays the logged
actions a_0..a_{t-1} from scratch (a separate code path from restore_pages.py's single pass) and checks
the rebuilt prompt against the logged prompt_sha; the page and the admissible actions it reaches must
equal what restored.jsonl stores for that step (i.e. what the annotators are shown).
Usage (webshop env, as restore_pages.py):
  LHCA_CREDIT_DIR=$C/lhca/credit $WS_PY spotcheck_restore.py --restored restored.jsonl \
      --source EPISODES.jsonl --keys 309:1 265:0 ...
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.environ['LHCA_CREDIT_DIR'])
from branch_llm import restore  # noqa: E402
from webshop_env import make_env  # noqa: E402


def main(args):
    keys = [tuple(int(x) for x in s.split(':')) for s in args.keys]
    want = set(keys)
    src = {}
    for line in open(args.source):
        e = json.loads(line)
        if (e['idx'], e['k']) in want:
            src[(e['idx'], e['k'])] = e
    stored = {}
    for line in open(args.restored):
        r = json.loads(line)
        if (r['idx'], r['k']) in want:
            stored[(r['idx'], r['k'])] = r
    env = make_env()
    tot = [0, 0, 0]
    for key in keys:
        e, r = src[key], stored[key]
        cnt = [0, 0, 0]
        for t in range(len(e['steps'])):
            state, obs, ok = restore(env, e, t)
            parts = obs.split(' [SEP] ')
            parts = parts[parts.index(state.task) + 1:]
            same = parts == r['steps'][t]['page'] and env.get_available_actions() == r['steps'][t]['avail']
            cnt = [cnt[0] + 1, cnt[1] + ok, cnt[2] + same]
        tot = [a + b for a, b in zip(tot, cnt)]
        print('idx=%d k=%d: %d steps, prompt_sha ok at %d, identical to the annotation page at %d'
              % (key[0], key[1], *cnt), flush=True)
    print('total: %d steps, prompt_sha ok at %d, identical to the annotation page at %d' % tuple(tot))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--restored', required=True)
    p.add_argument('--source', required=True)
    p.add_argument('--keys', nargs='+', required=True, help='idx:k')
    main(p.parse_args())
