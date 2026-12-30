"""Late-drift figure for the reward-noise article: python3 scripts/plot_nft_floor.py

Reads the nft_r_floor table in experiments/reward_noise_mnist/RESULTS_kl_drift.md (values at a few checkpoints only).
"""
import os
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / 'public' / 'figures'
PREVIEW = os.environ.get('PREVIEW')
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.titlesize': 13,
                     'axes.labelsize': 11, 'svg.fonttype': 'none', 'savefig.facecolor': 'white'})
BLUE, TEAL, GOLD, RED = '#3852c4', '#138579', '#b17624', '#b8433a'
text = (REPO / 'experiments/reward_noise_mnist/RESULTS_kl_drift.md').read_text().split('## nft_r_floor')[1]
rows = [[c.strip() for c in l.strip('|\n ').split('|')] for l in text.splitlines() if l.startswith('| ')]
T = {r[0]: dict(zip(rows[0], r)) for r in rows[1:]}
ARMS = [('f0 (old)', RED, 'no floor'), ('f0.3', GOLD, 'floor 0.3'), ('f0.45', TEAL, 'floor 0.45'), ('f0.5', BLUE, 'floor 0.5')]

for mobile in [False, True]:
    fig, axes = plt.subplots(2 if mobile else 1, 1 if mobile else 2, figsize=(5, 7.6) if mobile else (10.5, 3.9),
                             layout='constrained', sharey=True)
    for ax, (o, title) in zip(axes, [('muon', 'Muon, lr 3e-5'), ('adam1e-5', 'AdamW, lr 1e-5')]):
        for arm, c, lab in ARMS:
            r = T[f'{o}_b0.1_{arm}']
            its = [i for i in (200, 300, 400, 500, 600, 800) if not r[f'drift{i}'].startswith('-')]
            Y = np.array([[float(v) for v in r[f'drift{i}'].split('/')] for i in its])
            for s in range(3):
                ax.plot(its, Y[:, s], color=c, lw=.9, alpha=.4)
            ax.plot(its, np.exp(np.log(Y).mean(1)), color=c, lw=2.2, marker='o', ms=4, label=lab)
        ax.set_yscale('log'); ax.set_title(title); ax.set_xlabel('RL iteration')
        for s in ['top', 'right']:
            ax.spines[s].set_visible(False)
        ax.tick_params(labelsize=10, colors='#667080')
    for ax in axes if mobile else axes[:1]:
        ax.set_ylabel(r'drift from the base model')
    axes[0].legend(frameon=False, fontsize=9, loc='upper left')
    name = 'rn-nft-floor-mobile' if mobile else 'rn-nft-floor'
    fig.savefig(OUT / f'{name}.svg', bbox_inches='tight', pad_inches=.14)
    if PREVIEW:
        fig.savefig(Path(PREVIEW) / f'{name}.png', dpi=80, bbox_inches='tight')
    plt.close(fig)
