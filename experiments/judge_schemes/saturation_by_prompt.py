"""Same share of perfect scores, very different shares of dead groups, depending on how much prompts differ in difficulty.

Each prompt has a mean quality mu ~ N(m, tau^2); rollouts are N(mu, 1); the judge adds N(0, .5^2). A rollout gets a perfect
rubric score when it clears the hardest of the 8 checks (threshold 1.75). m is set so that 70% of rollouts are perfect.
A group (G = 16) counts as dead when all its rollouts are perfect. Exact up to numerical integration. Run: python3 saturation_by_prompt.py"""
import json
from math import erf, sqrt
from statistics import NormalDist
import numpy as np

Phi = np.vectorize(lambda x: .5 * (1 + erf(x / sqrt(2))))
S = sqrt(1 + .5**2); z = np.linspace(-8, 8, 4001); w = np.exp(-z**2 / 2); w /= w.sum()
out = []
for tau in (0, .5, 1, 2, 3, 4, 6):
    m = 1.75 + NormalDist().inv_cdf(.7) * sqrt(S**2 + tau**2)
    p = Phi((m + tau * z - 1.75) / S)
    out.append(dict(tau=tau, full=float((w * p).sum()), dead=float((w * p**16).sum()), all_fail=float((w * (1 - p)**16).sum())))
    print({k: round(v, 3) for k, v in out[-1].items()})
json.dump(out, open('saturation_by_prompt.json', 'w'), indent=1)
