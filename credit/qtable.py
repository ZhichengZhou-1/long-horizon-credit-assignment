"""Q-table and resume helpers of the branching scripts. Standard library only, so merge scripts can
use them without the WebShop env (branch_llm.py re-exports both)."""
import collections
import json
import os


def load_done(out_file):
    """Resume support: keep the complete lines of a cut-off branches.jsonl (a line cut off mid-write is
    dropped) and return the keys (idx, k, t, cand, m) of the branches already finished."""
    if not os.path.exists(out_file):
        return set()
    good = [l for l in open(out_file).read().split('\n') if l.strip() and l.endswith('}')]
    open(out_file, 'w').write(''.join(l + '\n' for l in good))
    return {(r['idx'], r['k'], r['t'], r['cand'], r['m']) for r in map(json.loads, good)}


def q_table(plan, results):
    """Q_hat per (task, t, candidate) and per-step regret / advantage of the original action."""
    agg = collections.defaultdict(list)
    for r in results:
        agg[(r['idx'], r['t'], r['cand'])].append(r)
    table = []
    for p in plan:
        cands = []
        for c in p['cands']:
            rs = agg.get((p['idx'], p['t'], c), [])
            if rs:
                cands.append({'cand': c, 'n': len(rs),
                              'q_score': sum(r['reward'] for r in rs) / len(rs),
                              'q_success': sum(r['won'] for r in rs) / len(rs)})
        if not cands:
            continue
        orig = next((c for c in cands if c['cand'] == p['orig']), None)
        best = max(cands, key=lambda c: c['q_score'])
        mean_q = sum(c['q_score'] for c in cands) / len(cands)
        table.append({**{k: p[k] for k in ('idx', 'k', 'kind', 't', 'orig', 'state_ok')},
                      'n_cands': len(cands), 'q_orig': orig and orig['q_score'],
                      'q_orig_success': orig and orig['q_success'],
                      'best_cand': best['cand'], 'q_best': best['q_score'],
                      'regret': orig and best['q_score'] - orig['q_score'],
                      'adv_vs_mean': orig and orig['q_score'] - mean_q, 'cands': cands})
    return table
