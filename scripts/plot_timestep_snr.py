"""The same photo at two resolutions: python3 scripts/plot_timestep_snr.py path/to/coffee.png

coffee.png is the CC0 photo by Rachel Michetti shipped with scikit-image (skimage/data/coffee.png).
Writes public/figures/tw-snr-*.svg.
"""
import base64
import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parents[1] / 'public' / 'figures'
RED, INK, MUTED = '#b8433a', '#23262d', '#667080'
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


for lang in T:
    for mobile in (False, True):
        photos(lang, mobile)
