"""Figures for the timestep-vs-loss-weighting article: python3 scripts/plot_timestep_weighting.py.

The toy figures read experiments/timestep_weighting/results.json (run toy_rf.py first).
Noise level s: s = 1 is pure noise, x_s = (1 - s) x + s eps.
"""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'public' / 'figures'
OUT.mkdir(parents=True, exist_ok=True)
PREVIEW = os.environ.get('PREVIEW')
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.titlesize': 12,
                     'axes.labelsize': 11, 'svg.fonttype': 'none', 'savefig.facecolor': 'white'})
BLUE, TEAL, GOLD, RED, GRAY = '#3852c4', '#138579', '#b17624', '#b8433a', '#83909e'
METHOD = {'A': ('A: sample from p*', BLUE), 'B': ('B: sample base, weight p*/base', RED),
          'C': ('C: sample ∝ p*·‖g‖ (oracle)', TEAL)}


def save(fig, name):
    fig.savefig(OUT / f'{name}.svg', bbox_inches='tight', pad_inches=.14)
    if PREVIEW and not name.endswith('mobile'):
        fig.savefig(Path(PREVIEW) / f'{name}.png', dpi=110, bbox_inches='tight')
    plt.close(fig)


def style(ax):
    for side in ['top', 'right']:
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=10, colors='#667080')


def logitnormal_pdf(s, m, sd):
    return np.exp(-(np.log(s / (1 - s)) - m) ** 2 / (2 * sd**2)) / (sd * np.sqrt(2 * np.pi) * s * (1 - s))


# ---------------------------------------------------------------- 1. shift = moving the logit mean
s = np.linspace(1e-4, 1 - 1e-4, 4000)
lam = np.linspace(-6, 8, 2000)
for mobile in [False, True]:
    fig, axes = plt.subplots(2 if mobile else 1, 1 if mobile else 2,
                             figsize=(5, 7.4) if mobile else (12, 3.9), layout='constrained')
    for shift, col in [(1, GRAY), (3, BLUE), (8, RED)]:
        m = np.log(shift)
        lab = 'no shift' if shift == 1 else f'shift {shift}  (mean + ln {shift} = {m:.2f})'
        axes[0].plot(s, logitnormal_pdf(s, m, 1.0), color=col, lw=2, label=lab)
        axes[1].plot(lam, np.exp(-(lam - m) ** 2 / 2) / np.sqrt(2 * np.pi), color=col, lw=2)
        axes[1].axvline(m, color=col, lw=1, ls=':')
    axes[0].set(xlabel='noise level σ  (1 = pure noise)', ylabel='density', title='Sampling density over σ', xlim=(0, 1))
    axes[1].set(xlabel='logit σ = log(σ / (1 − σ))', ylabel='density', title='The same three densities in logit space')
    axes[0].legend(frameon=False, fontsize=9, loc='upper left')
    axes[1].annotate('a shift only translates\nthe Gaussian', xy=(np.log(3), 0.30), xytext=(3.2, 0.33),
                     fontsize=9, color='#445', arrowprops=dict(arrowstyle='->', color='#889'))
    for ax in axes:
        style(ax)
    save(fig, 'tw-shift-mobile' if mobile else 'tw-shift')

# ---------------------------------------------------------------- 2. DiffSynth / Wan: sampling vs effective mass
u = np.linspace(1, 0, 1001)[:-1]
grid = 5 * u / (1 + 4 * u)
y = np.exp(-2 * ((grid * 1000 - 500) / 1000) ** 2)
w = (y - y.min()); w *= 1000 / w.sum()
ess = w.mean() ** 2 / (w**2).mean()
bins = np.linspace(0, 1, 11)
h_s = np.histogram(grid, bins)[0] / 1000
h_e = np.histogram(grid, bins, weights=w)[0] / w.sum()
for mobile in [False, True]:
    fig, axes = plt.subplots(2 if mobile else 1, 1 if mobile else 2,
                             figsize=(5, 7.6) if mobile else (12, 3.9), layout='constrained')
    ax = axes[0]
    dens = 5 / (5 - 4 * s) ** 2
    ax.plot(s, dens, color=BLUE, lw=2, label='sampling density p(σ) (shift-5 grid, uniform index)')
    ax.plot(grid, w, color=RED, lw=2, label='loss weight w(σ) (bell, mean 1)')
    ax.plot(s, dens * np.interp(s, grid[::-1], w[::-1]), color=TEAL, lw=2, ls='--', label='effective p(σ)·w(σ)')
    ax.set(xlabel='noise level σ  (1 = pure noise)', ylabel='density / weight', xlim=(0, 1), ylim=(0, 5.3),
           title='Two reweightings on the same axis')
    ax.legend(frameon=False, fontsize=8.5, loc='upper left')
    ax = axes[1]
    xc = (bins[:-1] + bins[1:]) / 2
    ax.bar(xc - 0.022, h_s, width=0.042, color=BLUE, label='share of samples')
    ax.bar(xc + 0.022, h_e, width=0.042, color=TEAL, label='share of effective weight')
    ax.annotate(f'{h_s[-1]:.0%} of samples,\n{h_e[-1]:.0%} of the weight', xy=(0.95, h_s[-1]), xytext=(0.48, 0.31),
                fontsize=9, color='#445', arrowprops=dict(arrowstyle='->', color='#889'))
    ax.text(0.02, 0.37, f'weight ESS / N = {ess:.2f}', fontsize=10, color='#334')
    ax.set(xlabel='noise level σ (bins of 0.1)', ylabel='fraction', xlim=(0, 1), ylim=(0, 0.4),
           title='Where the batch goes vs where the gradient comes from')
    ax.legend(frameon=False, fontsize=9, loc='upper left', bbox_to_anchor=(0, 0.92))
    for ax in axes:
        style(ax)
    save(fig, 'tw-diffsynth-mobile' if mobile else 'tw-diffsynth')

# ---------------------------------------------------------------- 3-4. toy experiment
res_path = ROOT / 'experiments' / 'timestep_weighting' / 'results.json'
if not res_path.exists():
    raise SystemExit(f'{res_path} missing: run experiments/timestep_weighting/toy_rf.py, then rerun this script')
R = json.loads(res_path.read_text())
cases = R['cases']
steps = np.arange(1, R['steps'] // R['eval_every'] + 1) * R['eval_every']
tail = slice(-R['steps'] // R['eval_every'] // 10, None)


def final(curves):
    """Geometric mean over seeds of the mean excess loss over the last 10% of training."""
    c = np.array(curves)
    if not np.all(np.isfinite(c)):
        return np.inf
    return float(np.exp(np.mean(np.log(c[:, tail].mean(1)))))


def best(case, method, opt):
    keys = [k for k in case['runs'] if k.startswith(f'{method}/{opt}/')]
    k = min(keys, key=lambda k: final(case['runs'][k]['curves']))
    return k, final(case['runs'][k]['curves'])


names = list(cases)
DRAW = [('C', TEAL, '--', 'C: sample ∝ p*·‖g‖ (oracle)'), ('A', BLUE, '-', 'A: sample from p*'),
        ('E', GOLD, ':', 'A with batch 64·ESS(B)'), ('B', RED, '-', 'B: base sampler, weight p*/base')]
for mobile in [False, True]:
    fig, axes = plt.subplots(4 if mobile else 1, 1 if mobile else 4,
                             figsize=(5, 13) if mobile else (15, 4.1), layout='constrained', sharey=True)
    for ax, name in zip(axes, names):
        case = cases[name]
        for me, col, ls, lab in DRAW:
            k, _ = best(case, me, 'adam')
            g = np.exp(np.log(np.array(case['runs'][k]['curves'])).mean(0))
            ax.plot(steps, g, color=col, lw=1.8 if ls != '-' else 1.5, ls=ls, label=lab)
        ax.set(xscale='log', yscale='log', xlabel='step')
        ax.set_title(case['label'], fontsize=10.5)
        ax.text(0.97, 0.95, f"ESS(B) = {case['ess']['B']:.2f}", transform=ax.transAxes, ha='right', va='top', fontsize=9, color='#334')
        style(ax)
    axes[0].set_ylabel('excess objective J(θ) − J*  (Adam)')
    axes[0].legend(frameon=False, fontsize=8, loc='lower left')
    save(fig, 'tw-toy-curves-mobile' if mobile else 'tw-toy-curves')

def ratio(n, num, den, opt):
    return best(cases[n], num, opt)[1] / best(cases[n], den, opt)[1]

for mobile in [False, True]:
    fig, axes = plt.subplots(3 if mobile else 1, 1 if mobile else 3,
                             figsize=(5, 11.5) if mobile else (16, 4.1), layout='constrained')
    x = np.arange(len(names))
    lab = [cases[n]['label'].split('\n')[1] for n in names]

    def bars(ax, series, ylabel, title, top=None):
        wdt = 0.8 / len(series)
        for j, (vals, col, label) in enumerate(series):
            xs = x + (j - (len(series) - 1) / 2) * wdt
            ax.bar(xs, vals, width=wdt * 0.92, color=col, label=label)
            for xi, vi in zip(xs, vals):
                ax.text(xi, vi, f'{vi:.2f}', ha='center', va='bottom', fontsize=8)
        ax.axhline(1, color='#556', lw=1, ls='--')
        ax.set(xticks=x, ylabel=ylabel)
        ax.set_title(title, fontsize=11)
        ax.set_xticklabels(lab, fontsize=8, rotation=12)
        if top:
            ax.set_ylim(0, top)
        ax.legend(frameon=False, fontsize=8, loc='upper left', ncol=2 if top else 1)
        style(ax)

    bars(axes[0], [([cases[n]['grad2_at_opt']['B'] / cases[n]['grad2_at_opt']['A'] for n in names], RED, 'B / A, measured'),
                   ([1 / cases[n]['ess']['B'] for n in names], GRAY, '1 / ESS(B), predicted'),
                   ([cases[n]['grad2_at_opt']['C'] / cases[n]['grad2_at_opt']['A'] for n in names], TEAL, 'C / A, measured')],
         'per-sample E‖w g‖² at θ*, relative to A', 'Gradient noise at the optimum')
    bars(axes[1], [([ratio(n, 'B', 'A', 'sgd') for n in names], GOLD, 'SGD'),
                   ([ratio(n, 'B', 'A', 'adam') for n in names], RED, 'Adam')],
         'final excess, B / A (each at its best lr)', 'Cost of weighting the loss instead')
    bars(axes[2], [([ratio(n, 'B', 'E', 'sgd') for n in names], GOLD, 'SGD'),
                   ([ratio(n, 'B', 'E', 'adam') for n in names], RED, 'Adam')],
         'final excess, B / (A at batch 64·ESS)', 'B behaves like A with a smaller batch', top=1.35)
    save(fig, 'tw-toy-summary-mobile' if mobile else 'tw-toy-summary')

print('figures written to', OUT)
for n in names:
    c = cases[n]
    print(n, 'ESS', {k: round(v, 3) for k, v in c['ess'].items()},
          'noise B/A %.2f (1/ESS %.2f) C/A %.2f' % (c['grad2_at_opt']['B'] / c['grad2_at_opt']['A'], 1 / c['ess']['B'], c['grad2_at_opt']['C'] / c['grad2_at_opt']['A']))
    for opt in ['sgd', 'adam']:
        b = {me: best(c, me, opt) for me in 'ABCE'}
        print('  ', opt, {me: (k.split('/')[-1], round(v, 5)) for me, (k, v) in b.items()},
              'B/A %.2f B/E %.2f C/A %.2f' % (b['B'][1] / b['A'][1], b['B'][1] / b['E'][1], b['C'][1] / b['A'][1]))
        if opt == 'adam':
            v = {me: np.mean([tr[-1] for tr in c['runs'][b[me][0]]['v']]) for me in 'AB'}
            vA_same = np.mean([tr[-1] for tr in c['runs'][f"A/adam/{b['B'][0].split('/')[-1]}"]['v']])
            print('     adam mean sqrt(vhat) at end, same lr: B %.4g vs A %.4g  ratio %.2f' % (v['B'], vA_same, v['B'] / vA_same))
