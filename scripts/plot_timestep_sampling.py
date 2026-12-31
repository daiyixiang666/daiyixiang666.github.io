"""Figure 1 of the timestep article: python3 scripts/plot_timestep_sampling.py

Each row is one model at one training resolution. Left: density of the noise level sigma (1 = pure noise).
Right: the same samples by SNR after averaging the image back to 256 x 256, which multiplies the
per-pixel SNR ((1 - s) / s)^2 by k^2 = training area / 256^2. Both panels have more noise on the right.
Writes the SVG directly, in Chinese and English, for wide and narrow screens.
"""
from math import exp, log, sqrt
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / 'public' / 'figures'
BLUE, TEAL, INK, MUTED, GRID = '#3852c4', '#138579', '#23262d', '#667080', '#dfe3e8'
FONT = "-apple-system, 'PingFang SC', 'Noto Sans SC', 'Microsoft YaHei', Arial, sans-serif"
# name, training size, k^2, logit-sigma mean, sd (None = uniform sigma).
# A shift s adds ln s to the mean; scaling the noise by c adds ln c (JiT, SenseNova-U1).
ROWS = [
    ('SiT', '256²', 1, None, None),
    ('SD3 / LightningDiT', '256²', 1, 0, 1),
    ('JiT', '256²', 1, .8, .8),
    ('JiT', '1024²', 16, .8 + log(4), .8),
    ('Sana', '512²', 4, log(3), 1),
    ('Sana', '1024²', 16, log(3), 1),
    ('SenseNova-U1', '1024²', 16, .8 + log(4), .8),
    ('SenseNova-U1', '2048²', 64, .8 + log(8), .8),
    'video',
    ('HunyuanVideo-1.5', '480p', 848 * 480 / 256**2, log(3), 1),
    ('MAGI-1', '720p', 1280 * 720 / 256**2, log(3), .5),
    ('Cosmos-Predict2.5', '720p', 1280 * 704 / 256**2, log(5), 1),
    'rae',
    ('RAE', '256²', 1, log(sqrt(48)), 1),
]
T = {'zh': dict(left='噪声水平 σ', right='考虑分辨率后的 SNR', video='视频：只按单帧分辨率换算', rae='shift 按 latent 维度算，和分辨率无关',
                clean='干净', noise='噪声大', med='中位数'),
     'en': dict(left='noise level σ', right='SNR with resolution', video='Video: only per-frame resolution is converted',
                rae='Shift set by latent dimension, not resolution', clean='clean', noise='noisy', med='median')}
LO, HI = 2.6, -3.4   # log10 SNR range, left to right


def logit_density(z, m, sd):
    """Density of logit(sigma), up to a constant."""
    return 1 / (2 + exp(z) + exp(-z)) if m is None else exp(-(z - m) ** 2 / (2 * sd * sd))


def draw(lang, mobile):
    t = T[lang]
    if mobile:
        W, L, R, step, h, fs, gap, top = 380, (8, 180), (200, 372), 68, 32, 13, 30, 34
    else:
        W, L, R, step, h, fs, gap, top = 780, (182, 412), (478, 728), 46, 34, 13.5, 32, 58
    H = top + sum(gap if isinstance(r, str) else step for r in ROWS) + 44
    bottom = H - 44
    XL = lambda s: L[0] + s * (L[1] - L[0])
    XR = lambda v: R[0] + (v - LO) / (HI - LO) * (R[1] - R[0])
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="{FONT}">',
         f'<rect width="{W}" height="{H}" fill="#fff"/>']

    def text(x, y, s, size=fs, fill=INK, anchor='middle', extra=''):
        o.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" {extra}>{s}</text>')
    halo = 'stroke="#fff" stroke-width="4" paint-order="stroke"'
    text(sum(L) / 2, 18, t['left'], 14, BLUE, extra='font-weight="600"')
    text(sum(R) / 2, 18, t['right'], 14, TEAL, extra='font-weight="600"')
    if not mobile:
        text(L[1] + 44, 42, t['med'], 11, MUTED, 'end')
        text(W - 6, 42, t['med'], 11, MUTED, 'end')
    for s, lab in ((0, '0'), (.25, '0.25'), (.5, '0.5'), (.75, '0.75'), (1, '1')):
        o.append(f'<line x1="{XL(s):.1f}" x2="{XL(s):.1f}" y1="{top - 6}" y2="{bottom}" stroke="{GRID}"/>')
        text(XL(s), bottom + 16, lab, 11, MUTED, 'start' if mobile and s == 0 else 'middle')
    for v, lab in ((2, '100'), (1, '10'), (0, '1'), (-1, '0.1'), (-2, '0.01'), (-3, '0.001')):
        o.append(f'<line x1="{XR(v):.1f}" x2="{XR(v):.1f}" y1="{top - 6}" y2="{bottom}" stroke="{GRID}"/>')
        text(XR(v), bottom + 16, lab, 10 if mobile else 11, MUTED)
    for a, b in (L, R):
        text(a, bottom + 35, '← ' + t['clean'], 11, MUTED, 'start')
        text(b, bottom + 35, t['noise'] + ' →', 11, MUTED, 'end')

    base = top
    for r in ROWS:
        if isinstance(r, str):
            base += gap
            text(8, base - 5, t[r], 12, MUTED, 'start', halo)
            continue
        name, res, k2, m, sd = r
        base += step
        ss = [i / 400 for i in range(1, 400)]
        left = [logit_density(log(s / (1 - s)), m, sd) / (s * (1 - s)) for s in ss]
        vs = [LO + (HI - LO) * i / 300 for i in range(301)]
        right = [logit_density(-(v * log(10) - log(k2)) / 2, m, sd) for v in vs]
        for (a, b), xs, ys, col in ((L, [XL(s) for s in ss], left, BLUE), (R, [XR(v) for v in vs], right, TEAL)):
            peak = max(ys) * (2 if m is None and col == BLUE else 1)
            pts = ' '.join(f'{x:.1f},{base - h * y / peak:.1f}' for x, y in zip(xs, ys))
            o.append(f'<polygon points="{a},{base} {pts} {b},{base}" fill="{col}" fill-opacity=".18"/>')
            o.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="1.8"/>')
            o.append(f'<line x1="{a}" x2="{b}" y1="{base}" y2="{base}" stroke="{MUTED}" stroke-width=".8"/>')
        mean = m or 0
        smed, snr = 1 / (1 + exp(-mean)), k2 * exp(-2 * mean)
        snr_s = f'{snr:.1f}' if snr >= .95 else f'{snr:.2f}'
        o.append(f'<circle cx="{XL(smed):.1f}" cy="{base}" r="4" fill="{BLUE}" stroke="#fff" stroke-width="1.5"/>')
        o.append(f'<circle cx="{XR(log(snr) / log(10)):.1f}" cy="{base}" r="4" fill="{TEAL}" stroke="#fff" stroke-width="1.5"/>')
        if mobile:
            text(8, base - h - 11, f'{name}, {res}', fs, INK, 'start', halo)
            text(R[1], base - h - 11, f'<tspan fill="{BLUE}">σ {smed:.2f}</tspan>  <tspan fill="{TEAL}" dx="6">SNR {snr_s}</tspan>', 12, INK, 'end', halo)
        else:
            text(L[0] - 12, base - 6, f'{name}, {res}', fs, INK, 'end')
            text(L[1] + 44, base - 6, f'{smed:.2f}', fs, BLUE, 'end', 'font-weight="600"')
            text(W - 6, base - 6, snr_s, fs, TEAL, 'end', 'font-weight="600"')
    (OUT / f'tw-sampling-{lang}{"-mobile" if mobile else ""}.svg').write_text('\n'.join(o + ['</svg>']))


for lang in T:
    for mobile in (False, True):
        draw(lang, mobile)
