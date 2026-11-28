"""Timestep reweighting vs loss reweighting on a convex rectified-flow toy.

    python3 experiments/timestep_weighting/toy_rf.py      # writes results.json next to this file

Model: v_hat(z, s) = phi(z, s)^T theta, with fixed random Fourier + Legendre features, so the
training objective is a quadratic in theta and its exact optimum theta* is computable.
Data: 8 Gaussians on a circle in 2D. Path: z = (1-s) x + s eps (s = 1 is pure noise), target v = eps - x.

Every case fixes ONE target objective  J(theta) = E_{s ~ p*} || v_hat - v ||^2  and realises it three ways:
  A  sample s ~ p*, weight 1                                   (timestep reweighting)
  B  sample s from the case's base sampler, weight p*/base     (loss reweighting)
  C  sample s ~ q, q ∝ p* · rms||g_s(theta*)||, weight p*/q     (variance-optimal proposal, oracle)
All three are unbiased for the same gradient, so they share theta*. Only the second moment differs.
  E  same as A but with batch size BATCH · ESS(B): theory says B at batch N behaves like A at batch N · ESS.
"""
import json
import math
import multiprocessing as mp
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D_RFF, K_LEG = 512, 6
BATCH, STEPS, EVAL_EVERY, SEEDS = 64, 20000, 100, 3
N_QUAD = 2_000_000          # samples used to build the exact quadratic objective
FEAT = np.random.default_rng(0)
W = FEAT.normal(size=(2, D_RFF)) * FEAT.choice([0.5, 1, 2, 4], size=D_RFF)
A_FREQ = FEAT.normal(size=D_RFF) * FEAT.choice([1, 3, 8], size=D_RFF)
B_PHASE = FEAT.uniform(0, 2 * np.pi, size=D_RFF)
CENTERS = 1.6 * np.stack([np.cos(np.arange(8) * np.pi / 4), np.sin(np.arange(8) * np.pi / 4)], 1)


def legendre(u, k):
    out = [np.ones_like(u), u]
    for n in range(1, k - 1):
        out.append(((2 * n + 1) * u * out[n] - n * out[n - 1]) / (n + 1))
    return np.stack(out[:k], -1)


def features(z, s):
    rff = np.sqrt(2 / D_RFF) * np.cos(z @ W + s[:, None] * A_FREQ + B_PHASE)
    P = legendre(2 * s - 1, K_LEG)
    lin = 0.3 * (z[:, :, None] * P[:, None, :]).reshape(len(s), -1)
    return np.concatenate([rff, lin, 0.3 * P], 1)


def draw(rng, s):
    x = CENTERS[rng.integers(0, 8, len(s))] + 0.12 * rng.normal(size=(len(s), 2))
    eps = rng.normal(size=(len(s), 2))
    z = (1 - s[:, None]) * x + s[:, None] * eps
    return features(z, s), eps - x


# ------------------------------------------------------------------ target distributions
def logitnormal_pdf(s, m, sd):
    return np.exp(-(np.log(s / (1 - s)) - m) ** 2 / (2 * sd**2)) / (sd * np.sqrt(2 * np.pi) * s * (1 - s))


def diffsynth_grid():
    """DiffSynth-Studio's Wan training grid and its bell weight (flow_match.py, commit f690e468)."""
    u = np.linspace(1, 0, 1001)[:-1]
    sig = 5 * u / (1 + 4 * u)
    y = np.exp(-2 * ((sig * 1000 - 500) / 1000) ** 2)
    w = y - y.min()
    return sig, w * (1000 / w.sum())


class Case:
    """p* is either logit-normal (continuous, base = uniform) or DiffSynth's grid (discrete)."""

    def __init__(self, name, label, m=None, sd=None):
        self.name, self.label, self.m, self.sd = name, label, m, sd
        if m is None:
            self.grid, self.bw = diffsynth_grid()          # base: uniform index, weight bw
            self.mass = self.bw / self.bw.sum()            # p* on the grid
        self.q = None

    def pdf(self, s):                                       # continuous cases only
        return logitnormal_pdf(s, self.m, self.sd)

    def sample_A(self, rng, n):
        if self.m is None:
            return self.grid[rng.choice(1000, n, p=self.mass)], np.ones(n)
        return 1 / (1 + np.exp(-(self.m + self.sd * rng.normal(size=n)))), np.ones(n)

    def sample_B(self, rng, n):
        if self.m is None:
            i = rng.integers(0, 1000, n)
            return self.grid[i], self.bw[i]
        s = rng.uniform(1e-6, 1 - 1e-6, n)
        return s, self.pdf(s)

    def sample_C(self, rng, n):
        if self.m is None:
            i = rng.choice(1000, n, p=self.q)
            return self.grid[i], self.mass[i] / self.q[i]
        g, cdf, qd = self.q
        s = np.interp(rng.uniform(size=n), cdf, g)
        return s, self.pdf(s) / np.interp(s, g, qd)


CASES = [
    Case('ln01', 'logit-normal(0, 1)\nSD3 default', 0.0, 1.0),
    Case('diffsynth', 'DiffSynth / Wan\nshift-5 grid × bell', None),
    Case('sd3shift3', 'logit-normal(ln 3, 1)\nSD3 + shift 3', math.log(3), 1.0),
    Case('sensenova', 'logit-normal(2.19, 0.8)\nSenseNova, L = 1024', 2.19, 0.8),
]


# ------------------------------------------------------------------ exact objective
def quadratic(case):
    rng = np.random.default_rng(1)
    d = D_RFF + 3 * K_LEG
    A, b, c = np.zeros((d, d)), np.zeros((d, 2)), 0.0
    for _ in range(N_QUAD // 20_000):
        s, _ = case.sample_A(rng, 20_000)
        Phi, v = draw(rng, s)
        A += Phi.T @ Phi; b += Phi.T @ v; c += (v**2).sum()
    A, b, c = A / N_QUAD, b / N_QUAD, c / N_QUAD
    theta = np.linalg.solve(A + 1e-10 * np.eye(d), b)
    jstar = c - 2 * (b * theta).sum() + (theta * (A @ theta)).sum()
    return A, theta, jstar


def grad_rms_curve(theta, grid):
    """rms ||per-sample gradient|| at theta for each noise level on `grid`."""
    rng = np.random.default_rng(2)
    out = []
    for s0 in grid:
        Phi, v = draw(rng, np.full(4000, s0))
        r = Phi @ theta - v
        out.append(np.sqrt(np.mean(4 * (Phi**2).sum(1) * (r**2).sum(1))))
    return np.array(out)


def second_moment(case, sampler, theta, n=200_000):
    """E ||w g||^2 per sample at theta (= gradient noise, since the mean gradient vanishes at theta*)."""
    rng = np.random.default_rng(3)
    s, w = sampler(rng, n)
    Phi, v = draw(rng, s)
    r = Phi @ theta - v
    return float(np.mean(w**2 * 4 * (Phi**2).sum(1) * (r**2).sum(1))), float(w.mean() ** 2 / (w**2).mean())


# ------------------------------------------------------------------ training
def train(args):
    ci, method, opt, lr, seed = args
    case = PREP[ci]['case']; A, ts = PREP[ci]['A'], PREP[ci]['theta']
    sampler = {'A': case.sample_A, 'B': case.sample_B, 'C': case.sample_C, 'E': case.sample_A}[method]
    batch = max(1, round(BATCH * PREP[ci]['ess_B'])) if method == 'E' else BATCH
    rng = np.random.default_rng(1000 + seed)
    theta = np.zeros_like(ts); m = np.zeros_like(ts); v2 = np.zeros_like(ts)
    curve, vtrace = [], []
    for k in range(1, STEPS + 1):
        s, w = sampler(rng, batch)
        Phi, v = draw(rng, s)
        g = 2 * Phi.T @ (w[:, None] * (Phi @ theta - v)) / batch
        if opt == 'sgd':
            theta -= lr * g
        else:
            m = 0.9 * m + 0.1 * g; v2 = 0.999 * v2 + 0.001 * g * g
            mh, vh = m / (1 - 0.9**k), v2 / (1 - 0.999**k)
            theta -= lr * mh / (np.sqrt(vh) + 1e-8)
        if k % EVAL_EVERY == 0:
            e = theta - ts
            curve.append(float((e * (A @ e)).sum()))
            if opt == 'adam':
                vtrace.append(float(np.sqrt(vh).mean()))
            if not np.isfinite(curve[-1]) or curve[-1] > 1e6:
                curve += [float('nan')] * (STEPS // EVAL_EVERY - len(curve)); break
    return args, curve, vtrace


PREP = {}


def main():
    LR = {'sgd': [0.01, 0.03, 0.1, 0.3, 1.0], 'adam': [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]}
    grid = np.linspace(0.005, 0.995, 100)
    summary = {}
    for ci, case in enumerate(CASES):
        A, theta, jstar = quadratic(case)
        rms = grad_rms_curve(theta, grid)
        if case.m is None:
            q = case.mass * np.interp(case.grid, grid, rms); case.q = q / q.sum()
        else:
            g = np.linspace(1e-5, 1 - 1e-5, 200_001)
            qd = case.pdf(g) * np.interp(g, grid, rms); qd /= np.trapezoid(qd, g)
            cdf = np.concatenate([[0], np.cumsum((qd[1:] + qd[:-1]) / 2 * np.diff(g))]); cdf /= cdf[-1]
            case.q = (g, cdf, qd)
        lam = np.linalg.eigvalsh(A)
        mom = {k: second_moment(case, f, theta) for k, f in
               [('A', case.sample_A), ('B', case.sample_B), ('C', case.sample_C)]}
        PREP[ci] = {'case': case, 'A': A, 'theta': theta, 'ess_B': mom['B'][1]}
        mom0 = {k: second_moment(case, f, np.zeros_like(theta))[0] for k, f in
                [('A', case.sample_A), ('B', case.sample_B), ('C', case.sample_C)]}
        summary[case.name] = {'label': case.label, 'jstar': float(jstar), 'lam_max': float(lam[-1]),
                              'grad2_at_opt': {k: v[0] for k, v in mom.items()},
                              'ess': {k: v[1] for k, v in mom.items()},
                              'grad2_at_init': mom0, 'rms_grid': grid.tolist(), 'rms': rms.tolist()}
        print(case.name, 'J*=%.4f' % jstar, 'lam_max=%.3f' % lam[-1],
              {k: ('%.3g' % v[0], 'ESS %.3f' % v[1]) for k, v in mom.items()}, flush=True)

    jobs = [(ci, me, opt, lr, sd) for ci in range(len(CASES)) for me in 'ABCE'
            for opt in LR for lr in LR[opt] for sd in range(SEEDS)]
    with mp.Pool(min(10, mp.cpu_count())) as pool:
        runs = pool.map(train, jobs, chunksize=2)
    for (ci, me, opt, lr, sd), curve, vtrace in runs:
        node = summary[CASES[ci].name].setdefault('runs', {}).setdefault(f'{me}/{opt}/{lr}', {'curves': [], 'v': []})
        node['curves'].append(curve); node['v'].append(vtrace)
    (HERE / 'results.json').write_text(json.dumps({'steps': STEPS, 'eval_every': EVAL_EVERY, 'batch': BATCH,
                                                   'lr': LR, 'cases': summary}))
    print('wrote', HERE / 'results.json')


if __name__ == '__main__':
    # build PREP once in the parent; workers inherit it through fork
    mp.set_start_method('fork')
    main()
