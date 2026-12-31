"""Ridge plot of training timestep distributions: python3 scripts/plot_timestep_sampling.py.

Writes the SVG directly (no plotting library), in Chinese and English, for wide and narrow screens.
sigma = 1 is pure noise. A shift s on logit-normal(m, sd) gives logit-normal(m + ln s, sd).
"""
from math import exp, log, pi, sqrt
from pathlib import Path
from statistics import NormalDist

OUT = Path(__file__).resolve().parents[1] / 'public' / 'figures'
BLUE, INK, MUTED, GRID = '#3852c4', '#23262d', '#667080', '#dfe3e8'
ROWS = [  # name, logit mean, logit sd (None = uniform)
    ('SD3 / LightningDiT', 0, 1),
    ('SiT / BLIP3o', None, None),
    ('JiT', .8, .8),
    ('Sana / HunyuanVideo-1.5', log(3), 1),
    ('MAGI-1', log(3), .5),
    ('Cosmos-Predict2.5', log(5), 1),
    ('RAE', log(sqrt(48)), 1),
    ('SenseNova-U1, 1024²', .8 + log(4), .8),
    ('SenseNova-U1, 2048²', .8 + log(8), .8),
]
TEXT = {'zh': ('噪声水平 σ', '0（干净）', '1（纯噪声）', 'σ > 0.7 的比例', '对应的单个像素 SNR'),
        'en': ('noise level σ', '0 (clean)', '1 (pure noise)', 'share with σ > 0.7', 'matching per-pixel SNR')}


def pdf(s, m, sd):
    if m is None:
        return 1.0
    return exp(-(log(s / (1 - s)) - m) ** 2 / (2 * sd * sd)) / (sd * sqrt(2 * pi) * s * (1 - s))


def draw(lang, mobile):
    axis, clean, noise, share, snr = TEXT[lang]
    if mobile:
        W, x0, x1, step, h, fs, top = 380, 12, 318, 66, 36, 13, 34
    else:
        W, x0, x1, step, h, fs, top = 780, 205, 675, 50, 38, 14, 30
    H = top + step * len(ROWS) + 74
    X = lambda s: x0 + s * (x1 - x0)
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
         f'font-family="-apple-system, \'PingFang SC\', \'Noto Sans SC\', \'Microsoft YaHei\', Arial, sans-serif" font-size="{fs}">',
         f'<rect width="{W}" height="{H}" fill="#fff"/>']
    bottom = top + step * len(ROWS)
    for g in (0, .25, .5, .75, 1):
        o.append(f'<line x1="{X(g):.1f}" x2="{X(g):.1f}" y1="{top - 4}" y2="{bottom}" stroke="{GRID}"/>')
    o.append(f'<line x1="{X(.7):.1f}" x2="{X(.7):.1f}" y1="{top - 4}" y2="{bottom}" stroke="{MUTED}" stroke-dasharray="4 4"/>')
    o.append(f'<text x="{W - 6}" y="16" text-anchor="end" fill="{MUTED}" font-size="{fs - 1}">{share}</text>')
    for i, (name, m, sd) in enumerate(ROWS):
        base = top + step * (i + 1)
        xs = [k / 600 for k in range(1, 600)]
        ys = [pdf(s, m, sd) for s in xs]
        peak = max(ys) if m is not None else 2.0
        pts = ' '.join(f'{X(s):.1f},{base - h * y / peak:.1f}' for s, y in zip(xs, ys))
        o.append(f'<polygon points="{X(0):.1f},{base} {pts} {X(1):.1f},{base}" fill="{BLUE}" fill-opacity=".2"/>')
        o.append(f'<polyline points="{pts}" fill="none" stroke="{BLUE}" stroke-width="1.8"/>')
        o.append(f'<line x1="{x0}" x2="{x1}" y1="{base}" y2="{base}" stroke="{MUTED}" stroke-width=".8"/>')
        med = .5 if m is None else 1 / (1 + exp(-m))
        o.append(f'<circle cx="{X(med):.1f}" cy="{base}" r="4" fill="{BLUE}" stroke="#fff" stroke-width="1.5"/>')
        p = .3 if m is None else 1 - NormalDist(m, sd).cdf(log(.7 / .3))
        o.append(f'<text x="{W - 6}" y="{base - 6}" text-anchor="end" fill="{INK}" font-weight="600">{100 * p:.0f}%</text>')
        if mobile:
            o.append(f'<text x="{x0}" y="{base - h - 10}" fill="{INK}" stroke="#fff" stroke-width="4" paint-order="stroke">{name}</text>')
        else:
            o.append(f'<text x="{x0 - 14}" y="{base - 6}" text-anchor="end" fill="{INK}">{name}</text>')
    o.append(f'<text x="{X(0):.1f}" y="{bottom + 20}" fill="{MUTED}">{clean}</text>')
    o.append(f'<text x="{X(1):.1f}" y="{bottom + 20}" text-anchor="end" fill="{MUTED}">{noise}</text>')
    o.append(f'<text x="{X(.5):.1f}" y="{bottom + 20}" text-anchor="middle" fill="{MUTED}">{axis}</text>')
    # the same axis read as per-pixel SNR = ((1 - s) / s)^2
    o.append(f'<line x1="{x0}" x2="{x1}" y1="{bottom + 34}" y2="{bottom + 34}" stroke="{MUTED}" stroke-width=".8"/>')
    for g, lab in ((0, '∞'), (.25, '9'), (.5, '1'), (.75, '0.11'), (1, '0')):
        o.append(f'<text x="{X(g):.1f}" y="{bottom + 51}" text-anchor="middle" fill="{MUTED}" font-size="{fs - 1}">{lab}</text>')
    o.append(f'<text x="{X(.5):.1f}" y="{bottom + 69}" text-anchor="middle" fill="{MUTED}">{snr}</text></svg>')
    (OUT / f'tw-sampling-{lang}{"-mobile" if mobile else ""}.svg').write_text('\n'.join(o))


for lang in TEXT:
    for mobile in (False, True):
        draw(lang, mobile)
