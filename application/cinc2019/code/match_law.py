"""Law of typical patients for the matched simulation of the CinC 2019 rotation design.

Typical patient i: series of length n_i (drawn from the CinC series lengths), y_it = a_i + exp(c_i) e_it, e an AR(1)
series with coefficient phi (drawn from the working correlations of the 105 rotations) and innovations from a law
(Gaussian, or the pooled patient-standardised whitened residuals of the CinC calibration patients), a and c jointly
Gaussian with SDs tau_a, tau_c and correlation r.  The three are chosen so that three robust summaries of the
simulated patients equal those of the 22,086 screened CinC patients: the robust SD of the patient means and of the
log within-patient SDs (both relative to the median within-patient SD) and their Spearman correlation.

    python3 -I match_law.py <matched folder>
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

OUT = Path(sys.argv[1])
target = json.loads((OUT / "data_summaries.json").read_text())
lengths = np.load(OUT / "lengths.npy")
phis = np.load(OUT / "phis.npy")
pool = np.load(OUT / "pool_resp_current.npy")
pool = (pool - pool.mean()) / pool.std()
rsd = lambda x: 1.4826 * np.median(np.abs(x - np.median(x)))


def innovations(rng, law, shape):
    return rng.normal(size=shape) if law == "gauss" else rng.choice(pool, size=shape)


def summaries(tau_a, tau_c, r, law, patients=40000, seed=1):
    rng = np.random.default_rng([20261207, 0, seed])
    n = rng.choice(lengths, patients)
    phi = rng.choice(phis, patients)
    z1, z2 = rng.normal(size=patients), rng.normal(size=patients)
    c = tau_c * z1
    a = tau_a * (r * z1 + np.sqrt(1 - r * r) * z2)
    means, sds = np.empty(patients), np.empty(patients)
    for L in np.unique(n):
        idx = np.flatnonzero(n == L)
        eta = innovations(rng, law, (idx.size, L))
        e = np.empty_like(eta)
        e[:, 0] = eta[:, 0]
        for t in range(1, L):
            e[:, t] = phi[idx] * e[:, t - 1] + np.sqrt(1 - phi[idx] ** 2) * eta[:, t]
        y = a[idx, None] + np.exp(c[idx])[:, None] * e
        means[idx], sds[idx] = y.mean(1), y.std(1, ddof=1)
    ms = np.median(sds)
    u, v = means / ms, np.log(sds / ms)
    return rsd(u), rsd(v), stats.spearmanr(u, v)[0]


def solve(law):
    ta, tc, r = 1.0, 0.3, 0.3
    for _ in range(3):
        def fit(index, lo, hi, setter):
            for _ in range(14):
                mid = 0.5 * (lo + hi)
                val = summaries(*setter(mid), law)[index]
                goal = [target["robust_sd_mean"], target["robust_sd_logsd"], target["spearman_mean_logsd"]][index]
                lo, hi = (mid, hi) if val < goal else (lo, mid)
            return 0.5 * (lo + hi)
        ta = fit(0, 0.0, 3.0, lambda x: (x, tc, r, ))
        tc = fit(1, 0.0, 1.5, lambda x: (ta, x, r))
        r = fit(2, -0.95, 0.95, lambda x: (ta, tc, x))
    got = summaries(ta, tc, r, law, seed=2)
    return {"tau_a": ta, "tau_c": tc, "r": r, "check_other_seed": [float(x) for x in got]}


if __name__ == "__main__":
    res = {law: solve(law) for law in ("gauss", "pool")}
    res["target"] = [target["robust_sd_mean"], target["robust_sd_logsd"], target["spearman_mean_logsd"]]
    (OUT / "matched_law.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
