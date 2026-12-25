"""Figures for the judge / RL / data article: python3 scripts/plot_judge_schemes.py.
Reads experiments/judge_schemes/results.json (run judges.py there first)."""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'public' / 'figures'
PREVIEW = os.environ.get('PREVIEW')
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.titlesize': 12,
                     'axes.labelsize': 11, 'svg.fonttype': 'none', 'savefig.facecolor': 'white'})
BLUE, TEAL, GOLD, RED, GRAY = '#3852c4', '#138579', '#b17624', '#b8433a', '#83909e'
NAME = {'cont': ('pointwise, continuous score', TEAL, '-'), 'rubric': ('pointwise, 8 yes/no checks', RED, '-'),
        'pivot': ('pairwise, one pivot', BLUE, '-'), 'cycle': ('pairwise, everyone plays twice', GOLD, '--'),
        'robin': ('pairwise, round robin (120 calls)', GRAY, ':')}
R = json.loads((ROOT / 'experiments/judge_schemes/results.json').read_text())


def save(fig, name):
    fig.savefig(OUT / f'{name}.svg', bbox_inches='tight', pad_inches=.14)
    if PREVIEW:
        fig.savefig(Path(PREVIEW) / f'{name}.png', dpi=80, bbox_inches='tight')
    plt.close(fig)


def panels(mobile, h=3.9):
    return plt.subplots(2 if mobile else 1, 1 if mobile else 2, figsize=(5, 7.6) if mobile else (12, h), layout='constrained')


def style(ax):
    for side in ['top', 'right']:
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=10, colors='#667080')


def rank(scheme, **k):
    return sorted((r for r in R['rank'] if r['scheme'] == scheme and r['m'] == 1 and all(r[a] == v for a, v in k.items())),
                  key=lambda r: (r['mu'], r['b']))


for mobile in [False, True]:
    tag = '-mobile' if mobile else ''
    fig, (a, b) = panels(mobile)
    for k in ['cont', 'rubric', 'pivot', 'cycle']:
        lab, c, ls = NAME[k]
        rs = rank(k, s=.5, b=0.)
        a.plot([r['mu'] for r in rs], [r['rho'] for r in rs], color=c, ls=ls, lw=2, label=lab)
    rs = rank('rubric', s=.5, b=0.)
    a.fill_between([r['mu'] for r in rs], 0, [r['full'] for r in rs], color=RED, alpha=.09, lw=0, label='share of perfect rubric scores')
    a.set(xlabel='mean true quality of the policy (improves during training)', ylabel='rank correlation with true quality',
          ylim=(0, 1), xlim=(-1, 4), title='Yes/no checks saturate as the policy improves')
    a.legend(frameon=False, fontsize=8.5, loc='lower left')
    for k in ['cont', 'pivot', 'cycle']:
        lab, c, ls = NAME[k]
        rs = rank(k, s=.5, mu=0.)
        b.plot([r['b'] for r in rs], [r['rho'] for r in rs], color=c, ls=ls, lw=2, label=lab)
    b.set(xlabel='drift of the judge\'s standard between calls (sd)', ylabel='rank correlation with true quality', ylim=(0, 1),
          xlim=(0, 2), title='A drifting standard hurts only pointwise scores')
    b.legend(frameon=False, fontsize=8.5, loc='lower left')
    for ax in (a, b): style(ax)
    save(fig, 'jd-rank' + tag)

    fig, axes = panels(mobile)
    top = 4 - .75 * R['cfg']['D'] * R['cfg']['SIG'] ** 2
    for ax, s in zip(axes, (.5, 1.)):
        for k in ['cont', 'rubric', 'pivot', 'cycle', 'robin']:
            lab, c, ls = NAME[k]
            cv = np.array([t['curve'] for t in R['train'] if t['scheme'] == k and t['s'] == s]).mean(0)
            ax.plot(top - cv, color=c, ls=ls, lw=1.9, label=lab)
        ax.set(yscale='log', xlabel='update', ylabel='gap to the best reachable quality', ylim=(1e-3, 8), xlim=(0, 399), title=f'perception noise s = {s}')
        style(ax)
    axes[0].legend(frameon=False, fontsize=8.5, loc='lower left')
    save(fig, 'jd-train' + tag)

    fig, ax = plt.subplots(figsize=(5, 3.9) if mobile else (7.6, 3.9), layout='constrained')
    J = np.array([1, 2, 4, 8]); s = .25; x = np.linspace(1, 8, 100)
    for how, lab, c in [('raw', 'centred only', TEAL), ('weight', 'group std, weighted by variance above noise', BLUE), ('group', 'divided by group std', RED)]:
        ax.plot(J, [next(m['corr'] for m in R['merge'] if m['J'] == j and m['how'] == how) for j in J], 'o-', color=c, lw=1.9, label=lab)
    ax.plot(x, 1 / np.sqrt((1 + s**2) * x), color=GRAY, ls=':', lw=1.6, label='theory for group std')
    ax.set(xlabel='number of rewards (only one still informative)', ylabel='correlation with the informative signal', ylim=(0, 1), xticks=J)
    ax.legend(frameon=False, fontsize=8.5, loc='lower left'); style(ax)
    save(fig, 'jd-merge' + tag)

for s in (.5, 1.):
    c = {k: np.array([t['curve'] for t in R['train'] if t['scheme'] == k and t['s'] == s]).mean(0) for k in ('cont', 'rubric', 'pivot', 'cycle', 'robin')}
    behind = np.where(c['pivot'] <= c['rubric'])[0][-1]
    print(s, 'pivot last behind rubric at step', int(behind), 'final gaps', {k: round(float(top - v[-1]), 3) for k, v in c.items()})
