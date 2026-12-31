"""Figures on noise level vs SNR: python3 scripts/plot_timestep_snr.py path/to/coffee.png

coffee.png is the CC0 photo by Rachel Michetti shipped with scikit-image (skimage/data/coffee.png).
Writes tw-snr-* (the same photo at two resolutions) and tw-snr-dist-* (several models, converted for resolution).
"""
import base64
import io
import sys
from math import exp, log, sqrt
from pathlib import Path

import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parents[1] / 'public' / 'figures'
BLUE, RED, INK, MUTED, GRID = '#3852c4', '#b8433a', '#23262d', '#667080', '#dfe3e8'
FONT = "-apple-system, 'PingFang SC', 'Noto Sans SC', 'Microsoft YaHei', Arial, sans-serif"
N, K = 64, 4                      # low resolution, side ratio
S = .7                            # noise level
S2 = K * S / (1 + (K - 1) * S)    # shifted so the block-averaged SNR matches

rng = np.random.default_rng(0)
photo = Image.open(sys.argv[1]).convert('RGB').crop((110, 0, 510, 400)).resize((N * K, N * K), Image.LANCZOS)
hi = np.asarray(photo, dtype=float)
hi = (hi - hi.mean()) / hi.std()


def pool(a):
    return a.reshape(N, K, N, K, 3).mean((1, 3))


lo = pool(hi)
eps = rng.standard_normal(hi.shape)
inputs = [(1 - S) * lo + S * rng.standard_normal(lo.shape), (1 - S) * hi + S * eps, (1 - S2) * hi + S2 * eps]
rows = [inputs, [inputs[0], pool(inputs[1]), pool(inputs[2])]]


def snr(s, n=1):
    return n * ((1 - s) / s) ** 2


# check the formula on the actual averaged noise
for s, z in ((S, inputs[1]), (S2, inputs[2])):
    noise = pool(z) - (1 - s) * lo
    print(f'sigma={s:.3f} pixel SNR={snr(s):.4f} block SNR formula={snr(s, K * K):.3f} measured={((1 - s) / noise.std()) ** 2:.3f}')


def uri(z, size=256):
    z = (z - z.mean()) / z.std()
    im = Image.fromarray(np.uint8(np.clip(z / 5 + .5, 0, 1) * 255)).resize((size, size), Image.NEAREST)
    b = io.BytesIO()
    im.save(b, 'PNG')
    return 'data:image/png;base64,' + base64.b64encode(b.getvalue()).decode()


uris = [[uri(z) for z in r] for r in rows]
T = {'zh': dict(cols=[(f'{N}²', f'σ = {S:.2f}'), (f'{N * K}²', f'σ = {S:.2f}'), (f'{N * K}²', f'σ = {S2:.2f}')],
                rows=['网络的输入', f'平均成 {N}² 之后'], pix='单个像素的 SNR', blk='平均后的 SNR'),
     'en': dict(cols=[(f'{N}²', f'σ = {S:.2f}'), (f'{N * K}²', f'σ = {S:.2f}'), (f'{N * K}²', f'σ = {S2:.2f}')],
                rows=['network input', f'averaged down to {N}²'], pix='per-pixel SNR', blk='SNR after averaging')}
VALS = [[snr(S), snr(S), snr(S2)], [snr(S), snr(S, K * K), snr(S2, K * K)]]


def head(W, H):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="{FONT}">',
            f'<rect width="{W}" height="{H}" fill="#fff"/>']


def text(x, y, s, size=14, fill=INK, anchor='middle', extra=''):
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" {extra}>{s}</text>'


def photos(lang, mobile):
    t = T[lang]
    if mobile:   # one row per setting, two columns
        P, G, W = 170, 12, 352
        o, y = head(W, 3 * 242 + 26), 0
        for j, r in enumerate(t['rows']):
            o.append(text(P / 2 + j * (P + G), 16, r, 13, MUTED))
        for c, (res, sig) in enumerate(t['cols']):
            y = 26 + c * 242
            o.append(text(0, y + 18, f'{res}, {sig}', 14, INK, 'start', 'font-weight="600"'))
            for j in range(2):
                x = j * (P + G)
                o.append(f'<image x="{x}" y="{y + 26}" width="{P}" height="{P}" href="{uris[j][c]}"/>')
                o.append(text(x + P / 2, y + 26 + P + 17, f'SNR {VALS[j][c]:.2g}', 13, RED if j and c == 1 else INK))
    else:
        P, G, L, W = 215, 16, 100, 780
        o = head(W, 2 * 246 + 50)
        for c, (res, sig) in enumerate(t['cols']):
            x = L + c * (P + G)
            o.append(text(x + P / 2, 18, res, 15, INK, extra='font-weight="600"'))
            o.append(text(x + P / 2, 38, sig, 14, MUTED))
            for j in range(2):
                y = 50 + j * 246
                o.append(f'<image x="{x}" y="{y}" width="{P}" height="{P}" href="{uris[j][c]}"/>')
                o.append(text(x + P / 2, y + P + 19, f'{[t["pix"], t["blk"]][j]} {VALS[j][c]:.2g}', 13, RED if j and c == 1 else INK))
        for j, r in enumerate(t['rows']):
            y = 50 + j * 246 + P / 2
            words = r.split(' ') if lang == 'en' else ([r] if j == 0 else ['平均成', f'{N}² 之后'])
            for i, w in enumerate(words):
                o.append(text(L - 14, y + (i - (len(words) - 1) / 2) * 18 + 5, w, 13, MUTED, 'end'))
    (OUT / f'tw-snr-{lang}{"-mobile" if mobile else ""}.svg').write_text('\n'.join(o + ['</svg>']))


# name, training size, side ratio squared k^2 relative to 256 x 256, logit-sigma mean, sd
# Noise scaling by c is the same as adding ln c to the mean (JiT, SenseNova-U1).
ROWS = [
    ('LightningDiT', '256²', 1, 0, 1),
    ('Sana', '512²', 4, log(3), 1),
    ('Sana', '1024²', 16, log(3), 1),
    ('JiT', '256²', 1, .8, .8),
    ('JiT', '1024²', 16, .8 + log(4), .8),
    ('SenseNova-U1', '1024²', 16, .8 + log(4), .8),
    ('SenseNova-U1', '2048²', 64, .8 + log(8), .8),
    None,
    ('HunyuanVideo-1.5', '480p', 848 * 480 / 256**2, log(3), 1),
    ('Cosmos-Predict2.5', '720p', 1280 * 704 / 256**2, log(5), 1),
    ('MAGI-1', '720p', 1280 * 720 / 256**2, log(3), .5),
    None,
    ('RAE', '256²', 1, log(sqrt(48)), 1),
]
D = {'zh': dict(video='视频：只按单帧分辨率换算', rae='shift 按 latent 维度算，和分辨率无关', med='SNR 中位数', raw='单个像素的 SNR',
                eff='按分辨率换算后的 SNR', less='噪声更小', more='噪声更大'),
     'en': dict(video='Video: only per-frame resolution is converted', rae='Shift set by latent dimension, not resolution', med='median SNR',
                raw='per-pixel SNR', eff='SNR converted for resolution', less='less noise', more='more noise')}


def dist(lang, mobile):
    """log10 pixel SNR = -2 logit(sigma) / ln 10; averaging back to 256 x 256 multiplies the SNR by k^2."""
    d = D[lang]
    W, x0, x1, step, h, fs = (380, 12, 312, 62, 32, 13) if mobile else (780, 215, 680, 46, 34, 14)
    gap, top, lo_, hi_ = 34, 58, 2.6, -4.4
    X = lambda v: x0 + (v - lo_) / (hi_ - lo_) * (x1 - x0)
    H = top + sum(gap if r is None else step for r in ROWS) + 46
    bottom = H - 46
    o = head(W, H)
    lx = 12
    for col, lab, dash in ((BLUE, d['eff'], ''), (MUTED, d['raw'], ' stroke-dasharray="4 3"')):
        o.append(f'<line x1="{lx}" x2="{lx + 22}" y1="13" y2="13" stroke="{col}" stroke-width="2"{dash}/>')
        o.append(text(lx + 28, 18, lab, 12, INK, 'start'))
        lx += (178 if lang == 'zh' else 212)
    o.append(text(W - 6, 42, d['med'], 12, MUTED, 'end'))
    for v in range(2, -5, -1):
        o.append(f'<line x1="{X(v):.1f}" x2="{X(v):.1f}" y1="{top - 6}" y2="{bottom}" stroke="{GRID}"/>')
        lab = str(10 ** v) if v >= 0 else f'{10 ** v:.{-v}f}'
        o.append(text(X(v), bottom + 17, lab, 11, MUTED))
    base, notes = top, iter((d['video'], d['rae']))
    for r in ROWS:
        if r is None:
            base += gap
            o.append(text(x0 if mobile else 12, base - 6, next(notes), 12, MUTED, 'start', 'stroke="#fff" stroke-width="4" paint-order="stroke"'))
            continue
        name, res, k2, m, sd = r
        base += step
        mu, s10 = -2 * m / log(10), 2 * sd / log(10)
        xs = [lo_ + (hi_ - lo_) * i / 300 for i in range(301)]

        def curve(c):
            return ' '.join(f'{X(v):.1f},{base - h * exp(-(v - c) ** 2 / (2 * s10 * s10)):.1f}' for v in xs)
        eff = mu + log(k2) / log(10)
        o.append(f'<polygon points="{X(lo_):.1f},{base} {curve(eff)} {X(hi_):.1f},{base}" fill="{BLUE}" fill-opacity=".18"/>')
        if k2 > 1:
            o.append(f'<polyline points="{curve(mu)}" fill="none" stroke="{MUTED}" stroke-width="1.3" stroke-dasharray="4 3"/>')
        o.append(f'<polyline points="{curve(eff)}" fill="none" stroke="{BLUE}" stroke-width="1.9"/>')
        o.append(f'<line x1="{x0}" x2="{x1}" y1="{base}" y2="{base}" stroke="{MUTED}" stroke-width=".8"/>')
        o.append(f'<circle cx="{X(eff):.1f}" cy="{base}" r="4" fill="{BLUE}" stroke="#fff" stroke-width="1.5"/>')
        o.append(text(W - 6, base - 6, f'{10 ** eff:.2g}' if 10 ** eff < 1 else f'{10 ** eff:.1f}', fs, INK, 'end', 'font-weight="600"'))
        label = f'{name}, {res}'
        if mobile:
            o.append(text(x0, base - h - 8, label, fs, INK, 'start', 'stroke="#fff" stroke-width="4" paint-order="stroke"'))
        else:
            o.append(text(x0 - 14, base - 6, label, fs, INK, 'end'))
    o.append(text(x0, bottom + 36, '← ' + d['less'], 12, MUTED, 'start'))
    o.append(text((x0 + x1) / 2, bottom + 36, 'SNR', 12, MUTED))
    o.append(text(x1, bottom + 36, d['more'] + ' →', 12, MUTED, 'end'))
    (OUT / f'tw-snr-dist-{lang}{"-mobile" if mobile else ""}.svg').write_text('\n'.join(o + ['</svg>']))


for lang in T:
    for mobile in (False, True):
        photos(lang, mobile)
        dist(lang, mobile)
