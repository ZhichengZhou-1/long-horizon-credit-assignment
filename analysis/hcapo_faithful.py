"""How faithful is our HCAPO-style scoring to arXiv 2603.08754 (eq. 5-8, App. A)? Offline variants (reviewer point 2).

hcapo_score.py implements eq. 6 (length-normalised hindsight log-prob, T_temp = 5) and eq. 7 (ratio to the
within-trajectory mean, clipped to [0.8, 1.2]); compare_credit.py ranks steps by the UNCLIPPED ratio. Rows added here,
from the same hcapo_scores.jsonl files (no new forward passes):
  eq. 7 as published    rank by the clipped rho (ties at the clip bounds split at random)
  + App. A smoothing    rho~_t = 0.5 rho_t + 0.5 rho_{t+1} (alpha = 0.5; the last step keeps its own rho)
  eq. 5 as published    Q^H = rho * gamma^(T-t) * R with R = 0 on a failed run: every step gets Q^H = 0, so the
                        blame is a uniform draw (expected hits = chance) whatever the hindsight prompt says
  eq. 5, R = score      the same with the WebShop score in [0, 1] as R (not what HCAPO uses for WebShop): rho from
                        the run's own outcome (HCAPO's s_final), gamma = 0.95, blame the lowest Q^H; since R is
                        constant within a run this ranks by rho * gamma^(T-t), a prior towards early steps
  first step            reference for that prior: always blame t = 0
Eq. 8 (GRPO term + group normalisation of Q^H) is constant or monotone within one trajectory: no effect on a ranking.

Usage: python3 hcapo_faithful.py REEVAL_DIR FIRST_RUN_DIR HCAPO_ACTION_JSONL HCAPO_RESPONSE_JSONL SOURCE_EPISODES [RUDDER_JSONL]
"""
import collections
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_credit as cc  # noqa: E402

ALPHA, GAMMA = 0.5, 0.95


def split_max(score):
    m = max(score.values())
    ties = [t for t, s in score.items() if s == m]
    return {t: 1.0 / len(ties) for t in ties}


def main(reeval, first, hc_action, hc_resp, source, rudder=None):
    def rows(ctx):
        keys, gt, T = ctx['keys'], ctx['gt'], ctx['T']
        out = collections.OrderedDict()
        for label, path in (('action', hc_action), ('response', hc_resp)):
            sc = collections.defaultdict(dict)
            for r in cc.load(path):
                sc[(r['idx'], r['k'])][r['t']] = r
            n_fwd = sum(len(sc[k]) for k in keys) / len(keys)
            for field, sign, desc in (('rho_succ', -1, 'success hindsight, low'), ('rho_own', 1, 'own outcome, high')):
                for smooth in (False, True):
                    blame, score = {}, {}
                    for k in keys:
                        v = {t: r[field] for t, r in sc[k].items() if t in gt[k]}
                        if not v:
                            continue
                        if smooth:
                            v = {t: ALPHA * x + (1 - ALPHA) * v.get(t + 1, x) for t, x in v.items()}
                        score[k] = {t: sign * x for t, x in v.items()}
                        blame[k] = split_max(score[k])
                    name = 'HCAPO %s: %s, clipped rho%s' % (label, desc, ' + smoothing' if smooth else '')
                    out[name] = (blame, score, n_fwd, 'fwd')
            blame, score = {}, {}
            for k in keys:  # eq. 5 with the score as R: lowest Q^H = rho_own * gamma^(T-t) * R is blamed
                v = {t: r['rho_own'] * GAMMA ** (T[k] - t) * ctx['src'][k]['reward'] for t, r in sc[k].items()
                     if t in gt[k]}
                if v:
                    score[k] = {t: -x for t, x in v.items()}
                    blame[k] = split_max(score[k])
            out['HCAPO %s: eq. 5 with R = score, lowest Q^H' % label] = (blame, score, n_fwd, 'fwd')
        out['HCAPO eq. 5 as published (Q^H = 0 on failures)'] = (
            {k: {t: 1.0 / T[k] for t in gt[k]} for k in keys}, None, 0, '-')
        out['first step (t = 0)'] = ({k: 0 for k in keys}, None, 0, '-')
        return out

    cc.main(reeval, first, hc_action, hc_resp, source, rudder, extra=rows)


if __name__ == '__main__':
    main(*sys.argv[1:7])
