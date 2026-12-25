"""Toy study: how should a judge score a group of G rollouts?

Every rollout has a true quality q. One judge call sees either one rollout (pointwise) or two (pairwise).
Per image, perception noise is N(0, s^2) in every scheme, drawn afresh for each call, so no scheme gets a
better eye. On top of that a call can have its own strictness, N(0, b^2), shared by everything in that call:
it shifts a pointwise score but cancels when two images are compared in one call.
What differs between schemes is what the judge reports:
  cont      pointwise, reports the perceived quality itself (no ceiling)
  rubric    pointwise, reports the share of K yes/no checks passed; check k passes if perceived q > d_k
  pivot     pairwise, one random rollout is compared with each of the others; win / loss
  cycle     pairwise, G pairs along a random cycle, so each rollout plays exactly twice; score = wins - losses
  iid       pairwise, G pairs drawn independently, so some rollouts play often and some never; score = wins - losses
  knockout  pairwise, single-elimination bracket; score = round reached
  robin     pairwise, all G(G-1)/2 pairs; score = number of wins
Run: python3 judges.py   ->  results.json (a few seconds on a laptop CPU)
"""
import json, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

G, K = 16, 8
CHECKS = np.linspace(-1.75, 1.75, K)          # difficulty of the K rubric checks
CALLS = dict(cont=G, rubric=G, pivot=G - 1, cycle=G, iid=G, knockout=G - 1, robin=G * (G - 1) // 2)


def score(q, scheme, s, rng, m=1, b=0.):
    """q: (B, G) true qualities -> (B, G) scores. m: repeats (rubric/cont) or number of pivots (pivot)."""
    B, g = q.shape
    see = lambda x: x + s * rng.standard_normal(x.shape)
    solo = lambda x: x + np.hypot(s, b) * rng.standard_normal(x.shape)   # pointwise: one image per call
    if scheme == 'cont':
        return np.mean([solo(q) for _ in range(m)], 0)
    if scheme == 'rubric':
        return np.mean([(solo(q)[..., None] > CHECKS).mean(-1) for _ in range(m)], 0)
    if scheme == 'robin':
        i, j = np.triu_indices(g, 1)
        w = np.where(see(q[:, i]) > see(q[:, j]), 1., -1.)
        out = np.zeros_like(q)
        for n, (a, b) in enumerate(zip(i, j)):
            out[:, a] += w[:, n]; out[:, b] -= w[:, n]
        return out
    if scheme == 'iid':
        i = rng.integers(0, g, (B, g)); j = (i + rng.integers(1, g, (B, g))) % g; r = np.arange(B)
        out = np.zeros_like(q)
        for n in range(g):
            w = np.where(see(q[r, i[:, n]]) > see(q[r, j[:, n]]), 1., -1.)
            out[r, i[:, n]] += w; out[r, j[:, n]] -= w
        return out
    perm = rng.permuted(np.tile(np.arange(g), (B, 1)), axis=1)
    p = np.take_along_axis(q, perm, 1)
    if scheme == 'pivot':
        sp = np.zeros_like(p)
        for a in range(m):                    # pivot a against everyone; win=+1, loss=-1, the pivot itself 0
            w = np.where(see(p) > see(np.repeat(p[:, a:a + 1], g, 1)), 1., -1.)
            w[:, a] = 0
            sp += w
    elif scheme == 'cycle':
        w = np.where(see(p) > see(np.roll(p, -1, 1)), 1., -1.)
        sp = w - np.roll(w, 1, 1)
    elif scheme == 'knockout':
        sp = np.zeros_like(p); alive = np.tile(np.arange(g), (B, 1)); r = np.arange(B)[:, None]
        while alive.shape[1] > 1:
            a, b = alive[:, ::2], alive[:, 1::2]
            alive = np.where(see(p[r, a]) > see(p[r, b]), a, b)
            sp[r, alive] += 1
    out = np.empty_like(p); np.put_along_axis(out, perm, sp, 1)
    return out


def ranks(x):
    """Average ranks (ties share the mean rank)."""
    lt = (x[:, None, :] < x[:, :, None]).sum(-1); eq = (x[:, None, :] == x[:, :, None]).sum(-1)
    return lt + (eq + 1) / 2


def spearman(a, b):
    """Per-group Spearman correlation; a group with no variance carries no signal and counts as 0."""
    a, b = ranks(a), ranks(b)
    a = a - a.mean(1, keepdims=True); b = b - b.mean(1, keepdims=True)
    d = np.sqrt((a**2).sum(1) * (b**2).sum(1))
    return np.where(d > 0, (a * b).sum(1) / np.where(d > 0, d, 1), 0)


def rank_cell(args):
    scheme, mu, s, m, seed, b = args
    rng = np.random.default_rng(seed)
    B = 20000
    q = mu + rng.standard_normal((B, G))
    sc = score(q, scheme, s, rng, m, b)
    out = dict(scheme=scheme, mu=mu, s=s, m=m, b=b, rho=float(spearman(sc, q).mean()),
               flat=float((np.ptp(sc, axis=1) == 0).mean()))
    if scheme == 'rubric' and m == 1:
        again = score(q, scheme, s, rng, 1, b)
        i, j = np.triu_indices(G, 1)
        d1, d2 = sc[:, i] - sc[:, j], again[:, i] - again[:, j]
        out['full'] = float((sc == 1).mean())
        out['flip'] = float(((d1 * d2) <= 0)[d1 != 0].mean())   # ordered pairs that tie or reverse on re-judging
    if scheme in ('pivot', 'cycle', 'iid', 'knockout'):
        out['rho_robin'] = float(spearman(sc, score(q, 'robin', s, rng)).mean())
    return out


def merge_cell(args):
    """One informative reward plus J-1 saturated ones. Saturated: signal sd eps, judge noise sd s. Informative: signal sd 1.

    The target is the informative signal u. All rewards have weight 1; only the denominator changes."""
    J, how, s = args
    rng = np.random.default_rng(17); B, eps = 20000, .02
    u = rng.standard_normal((B, G))
    R = [u + s * rng.standard_normal((B, G))] + [eps * rng.standard_normal((B, G)) + s * rng.standard_normal((B, G)) for _ in range(J - 1)]
    tot = 0
    for r in R:
        d = r - r.mean(1, keepdims=True); sd = r.std(1, keepdims=True)
        if how == 'group':   z = d / sd                                   # per-group standard deviation
        if how == 'raw':     z = d                                        # centred only
        if how == 'weight':  z = d / sd * np.clip(1 - s**2 / sd**2, 0, 1)   # share of variance above the judge's own noise
        tot = tot + z
    a = tot - tot.mean(1, keepdims=True); v = u - u.mean(1, keepdims=True)
    return dict(J=J, how=how, s=s, corr=float(((a * v).sum(1) / np.sqrt((a**2).sum(1) * (v**2).sum(1))).mean()))


# ---- closed loop: a Gaussian policy trained with group-normalised advantages (GRPO without clipping)
D, SIG, LR, STEPS, P = 8, 0.35, 0.02, 400, 8


def train(args):
    """x ~ N(theta, SIG^2 I) in D dimensions; true quality q = Q0 - |x|^2 / 2 * C. P prompts per step."""
    scheme, s, m, seed = args
    rng = np.random.default_rng(1000 + seed)
    th = np.full(D, 3.0 / np.sqrt(D)); curve = []; flat = []
    qual = lambda x: 4.0 - 0.75 * (x**2).sum(-1)
    for t in range(STEPS):
        curve.append(float(4.0 - 0.75 * ((th**2).sum() + D * SIG**2)))
        e = rng.standard_normal((P, G, D)); q = qual(th + SIG * e)
        r = score(q, scheme, s, rng, m)
        sd = r.std(1, keepdims=True); flat.append(float((sd == 0).mean()))
        A = np.where(sd > 0, (r - r.mean(1, keepdims=True)) / np.where(sd > 0, sd, 1), 0)
        th = th + LR * (A[..., None] * e).mean((0, 1)) / 1.0
    return dict(scheme=scheme, s=s, m=m, seed=seed, curve=curve, flat=flat)


if __name__ == '__main__':
    t0 = time.time()
    mus = [round(x, 2) for x in np.arange(-1, 4.01, .5)]
    sig = [0., .25, .5, 1., 2.]
    cells = [(k, mu, s, 1, 7, 0.) for k in CALLS for mu in mus for s in sig]
    cells += [(k, mu, .5, m, 11, 0.) for k in ('pivot', 'rubric') for mu in (0., 3.) for m in (2, 4, 8)]
    bars = [0., .25, .5, .75, 1., 1.25, 1.5, 2.]
    cells += [(k, 0., .5, 1, 13, b) for k in ('cont', 'pivot', 'cycle') for b in bars[1:]]
    runs = [(k, s, 1, sd) for k in CALLS for s in (.5, 1.) for sd in range(20)]
    with ProcessPoolExecutor(8) as ex:
        R = list(ex.map(rank_cell, cells, chunksize=4)); T = list(ex.map(train, runs, chunksize=4))
        M = list(ex.map(merge_cell, [(J, h, .25) for J in (1, 2, 4, 8) for h in ('group', 'raw', 'weight')]))
    Path('results.json').write_text(json.dumps(dict(G=G, K=K, calls=CALLS, rank=R, train=T, merge=M,
        cfg=dict(D=D, SIG=SIG, LR=LR, STEPS=STEPS, P=P))))
    print('seconds', round(time.time() - t0, 1))
    get = lambda **k: next(r for r in R if all(r[a] == v for a, v in {'b': 0., **k}.items()))
    for s in sig:
        print('\nnoise', s, '\nmu       ' + ' '.join(f'{m:6.1f}' for m in mus))
        for k in CALLS: print(f'{k:9s}' + ' '.join(f"{get(scheme=k, mu=mu, s=s, m=1)['rho']:6.2f}" for mu in mus))
        for f in ('full', 'flat', 'flip'): print(f'rub {f:5s}' + ' '.join(f"{get(scheme='rubric', mu=mu, s=s, m=1)[f]:6.2f}" for mu in mus))
        print('vs robin', {k: round(get(scheme=k, mu=0., s=s, m=1)['rho_robin'], 2) for k in ('pivot', 'cycle', 'iid', 'knockout')})
    for r in R:
        if r['m'] > 1 or r['b'] > 0: print(r['scheme'], 'mu', r['mu'], 's', r['s'], 'm', r['m'], 'b', r['b'], round(r['rho'], 3))
    for x in M: print(x)
    print('exact pivot, no noise, G=16:', np.mean([spearman(np.sign(np.arange(G) - k)[None].astype(float), np.arange(G)[None].astype(float))[0] for k in range(G)]), 'limit', 3**.5 * np.pi / 8)
    print('\nmax quality', 4 - .75 * D * SIG**2)
    for s in (.5, 1.):
        for k in CALLS:
            c = np.array([t['curve'] for t in T if t['scheme'] == k and t['s'] == s]); f = np.array([t['flat'] for t in T if t['scheme'] == k and t['s'] == s])
            print(s, f'{k:9s}', 'q at 0/50/100/200/399:', np.round(c.mean(0)[[0, 50, 100, 200, 399]], 2), 'se', round(c[:, -1].std(ddof=1) / 20**.5, 3), 'flat end', round(f[:, -50:].mean(), 2))
