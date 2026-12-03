"""Figure: first-flip hit rate vs LLM calls per trajectory, replay vs VinePPO-style state values (reviewer point 2).

Reads state_value_baseline.py's OUT_PREFIX_curve.csv and OUT_PREFIX.json; writes OUT_PREFIX_budget.png and .pdf.
Three panels: all failed runs with a GT_all flip, always-fail tasks, mixed tasks. Points are expected hit rates over
random subsets, weighted to the 123 failed runs; bands are 95% bootstrap intervals. Both methods use the 'ties at
random' rule. The dashed line is the oracle state value (VinePPO-style on GT_all's own rollouts, optimistic).

Usage: python3 plot_state_value_budget.py OUT_PREFIX
"""
import csv
import json
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, AQUA = '#2a78d6', '#eb6834', '#1baf7a'  # categorical slots 1-3 (validated all-pairs)
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
REPLAY_LINE = ['replay M=1, %s' % c for c in ('1 alternative/state', '2 alternatives/state', '3 alternatives/state',
                                              '5 alternatives/state', '7 alternatives/state', '9 alternatives/state',
                                              'all candidates')] + ['replay M=2, all candidates',
                                                                    'replay M=3, all candidates',
                                                                    'replay M=4, all candidates']


def main(prefix):
    rows = list(csv.DictReader(open(prefix + '_curve.csv')))
    rep = json.load(open(prefix + '.json'))
    get = lambda method, rule: next(r for r in rows if r['method'] == method and r['rule'] == rule)
    replay = [get(m, 'no flip claimed: ties -> random') for m in REPLAY_LINE]
    adaptive = get('replay adaptive (1 + 3 to confirm)', 'no flip claimed: ties -> random')
    vine = [get('VinePPO-style K=%d' % K, 'largest drop, ties at random') for K in (1, 2, 4, 8, 12, 16, 20)]
    oracle = get('oracle state value (GT_all M=16)', 'largest drop, ties at random')
    panels = [('', 'All failed runs (%d with a flip step)' % int(replay[0]['n_flip'])),
              ('_always_fail', 'Always-fail tasks (%d)' % int(replay[0]['n_flip_always_fail'])),
              ('_mixed', 'Mixed tasks (%d)' % int(replay[0]['n_flip_mixed']))]
    chance = rep['chance_first_flip']

    plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                         'ytick.color': INK2, 'font.family': 'DejaVu Sans'})
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.7), sharey=True)
    for ax, (suf, title) in zip(axes, panels):
        col = 'w_first' + suf
        for pts, color, label in ((replay, BLUE, 'replay (action-level counterfactuals)'),
                                  (vine, ORANGE, 'VinePPO-style MC state values')):
            x = [float(r['calls_per_traj']) for r in pts]
            y = [100 * float(r[col]) for r in pts]
            lo = [100 * float(r[col + '_lo']) for r in pts]
            hi = [100 * float(r[col + '_hi']) for r in pts]
            ax.fill_between(x, lo, hi, color=color, alpha=0.13, linewidth=0)
            ax.plot(x, y, color=color, linewidth=2, marker='o', markersize=5.5, markeredgecolor='white',
                    markeredgewidth=1, label=label, zorder=3)
        ax.plot([float(adaptive['calls_per_traj'])], [100 * float(adaptive[col])], marker='D', markersize=6.5,
                color=BLUE, markeredgecolor='white', markeredgewidth=1, linestyle='none', zorder=4,
                label='replay, adaptive (1 + 3 to confirm)')
        ax.axhline(100 * float(oracle[col]), color=AQUA, linewidth=1.6, linestyle='--', zorder=2,
                   label='oracle state value (GT rollouts, optimistic)')
        key = {'': 'all', '_always_fail': 'always_fail', '_mixed': 'mixed'}[suf]
        ax.axhline(100 * chance[key][2][0], color=INK2, linewidth=1, linestyle=':', zorder=1, label='chance')
        ax.set_xscale('log')
        ax.set_xticks([50, 100, 200, 500, 1000, 2000])
        ax.set_xticklabels(['50', '100', '200', '500', '1000', '2000'])
        ax.minorticks_off()
        ax.set_xlim(40, 2600)
        ax.set_ylim(0, 100)
        ax.set_title(title, fontsize=10, color=INK, loc='left')
        ax.grid(axis='y', color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        ax.set_xlabel('LLM calls per failed trajectory (log scale)')
        # direct labels at the right end of each line (offsets chosen per panel to stay clear of the other marks)
        vine_off = (-78, 9) if suf == '_mixed' else (4, -12)
        ax.annotate('replay', (float(replay[-1]['calls_per_traj']), 100 * float(replay[-1][col])),
                    xytext=(4, 6), textcoords='offset points', color=INK, fontsize=8.5)
        ax.annotate('VinePPO-style', (float(vine[-1]['calls_per_traj']), 100 * float(vine[-1][col])),
                    xytext=vine_off, textcoords='offset points', color=INK, fontsize=8.5)
    axes[0].set_ylabel('First-flip hit rate (%, weighted)')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=5, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    for ext in ('png', 'pdf'):
        fig.savefig('%s_budget.%s' % (prefix, ext), dpi=200, facecolor='white')
    print('wrote %s_budget.png / .pdf' % prefix)


if __name__ == '__main__':
    main(sys.argv[1])
