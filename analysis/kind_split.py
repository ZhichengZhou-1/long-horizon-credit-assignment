"""Per-task-kind weighted earliest-flip rates for every compare_credit / hcapo_faithful row (no new data)."""
import contextlib, io, os, sys
REPO = os.path.expanduser('~/Desktop/long-horizon-credit-assignment/analysis')
sys.path.insert(0, REPO)
import compare_credit as cc, hcapo_faithful as hf
from independent_gt import weighted_rate
captured = {}
orig = cc.main
def wrap(*a, **kw):
    ctx = orig(*a, **kw); captured['ctx'] = ctx; return ctx
cc.main = wrap
args = sys.argv[1:]
with contextlib.redirect_stdout(io.StringIO()):
    hf.main(*args)
ctx = captured['ctx']
keys, gt_first, strata, sizes = ctx['keys'], ctx['gt_first'], ctx['strata'], ctx['sizes']
kind = {(p['idx'], p['k']): p['kind'] for p in ctx['plan16']}
pct = lambda r: '%3.0f%% [%2.0f,%3.0f]' % tuple(100 * x for x in r)
print('%-62s %-18s %-18s %-18s' % ('method', 'all', 'always-fail', 'mixed'))
for name, blame, rho in ctx['table']:
    cells = []
    for sub in (lambda k: True, lambda k: kind[k] == 'fail', lambda k: kind[k] == 'mixed'):
        cells.append(pct(weighted_rate(keys, strata, sizes, lambda k: cc.hit(blame.get(k), {gt_first[k]}),
                                       lambda k: k in gt_first and sub(k))))
    print('%-62s %-18s %-18s %-18s' % (name, *cells))
