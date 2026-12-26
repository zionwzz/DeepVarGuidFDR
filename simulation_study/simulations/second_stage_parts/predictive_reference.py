"""The final standardisation with the exact null law of the standardised score (equation (9) of the paper).

The reference routine fits a normal law to the centre of the reference set.  Referring a score z to that fit with a
Student law for the uncertainty of the fitted scale gives

    Phi^{-1}[ F_t,nu{ (z - mu_hat) / sqrt(s_hat^2 + v_mu) } ],        nu = 1 / (2 v_log_s).

The fitting routine (window by median and MAD, then mu +/- 2 s, at most ten updates) is equivariant under changes of
location and scale of the scores.  If the scores of the reference set are independent normal variables, the law of
the standardised score of a member that falls outside the final window therefore depends on nothing but the size n
of the reference set:

    P{ T > t } = E[ 1 - Phi( mu* + t sqrt(s*^2 + v*_mu) ) ],                                          (*)

(mu*, s*, v*_mu) being the fit of the routine to n - 1 standard normal scores and one score beyond the window.  The
expectation is computed by simulation of the routine, once for each n, and the final standardisation uses (*) in
place of the Student law.  For the level coordinate, whose location has a linear term in the volatility coordinate
x, the same holds given x:

    P{ T > t | x } = E[ 1 - Phi( mu* + beta* x + t sqrt(s*^2 + v*_mu + v*_beta x^2) ) ].

The routine, the windows and the standardised score are those of the reference routine.

(*) holds for scores beyond the window (|T| above about 2 to 3), which is where selections are decided; nearer the
centre it is a monotone approximation and no score there can be selected.  The lower tail is the mirror image.
The simulated fits (DRAWS per size of the reference set, fixed seed) are kept in the folder named by the environment
variable PREDICTIVE_CACHE, so that every analysis of a given size uses the same table.
"""
from __future__ import annotations

import math
import os

import numpy as np
from scipy import special

import reference_regression as rr

SEED = 20261129
FAR = 12.0                       # the member beyond the window, in standard units
DRAWS = 4000
_TABLES = {}


def _draws(n_ref, fit_reference, regression, draws, stream):
    """Fits of the routine to simulated reference sets of n_ref members, one of them beyond the window."""
    rng = np.random.default_rng([SEED, stream, n_ref, int(regression)])
    out = []
    for b in range(draws):
        level = rng.normal(size=n_ref)
        level[0] = FAR if b % 2 == 0 else -FAR            # sides alternate; (*) is used through its mirror image for the lower tail
        if not regression:
            fit = fit_reference(level)
            if fit["applied"]:
                sign = 1.0 if level[0] > 0 else -1.0
                out.append((sign * fit["mu"], 0.0, fit["s"], fit["v_mu"], 0.0))
            continue
        vol = rng.normal(size=n_ref)
        fit_c = fit_reference(vol)
        x, _ = rr.standardise_covariate(vol, fit_c)
        beta, v_beta = 0.0, 0.0
        slope = rr.fit_reference_regression(level, vol, fit_c)
        if slope["applied"]:
            beta, v_beta = slope["beta"], float(slope["covariance"][1, 1])
        fit = fit_reference(level - beta * x)
        if fit["applied"]:
            sign = 1.0 if level[0] > 0 else -1.0
            out.append((sign * fit["mu"], sign * beta, fit["s"], fit["v_mu"], v_beta))
    return np.asarray(out)


CACHE_DIR = os.environ.get("PREDICTIVE_CACHE", "")


def table(n_ref, fit_reference, regression=False, draws=DRAWS, stream=0):
    key = (int(n_ref), bool(regression), int(draws), int(stream))
    if key not in _TABLES:
        path = os.path.join(CACHE_DIR, "pivot_n%d_r%d_d%d_s%d.npy" % (key[0], int(key[1]), key[2], key[3])) if CACHE_DIR else ""
        if path and os.path.exists(path):
            _TABLES[key] = np.load(path)
        else:
            _TABLES[key] = _draws(int(n_ref), fit_reference, regression, draws, stream)
            if path:
                os.makedirs(CACHE_DIR, exist_ok=True)
                tmp = path + ".%d.tmp.npy" % os.getpid()
                np.save(tmp, _TABLES[key])
                os.replace(tmp, path)
    return _TABLES[key]


def predictive_score(standardised, x, tab):
    """Phi^{-1} of the exact null law (*) at the standardised scores; x is the standardised covariate (zeros without a term)."""
    t = np.asarray(standardised, float)
    x = np.zeros_like(t) if x is None else np.asarray(x, float)
    sign = np.where(t >= 0, 1.0, -1.0)
    a = np.abs(t)[:, None]
    xs = (sign * x)[:, None]                       # mirror image: a lower-tail score with covariate x is an upper-tail score with -x
    mu, beta, s, v_mu, v_beta = (tab[:, k][None, :] for k in range(5))
    arg = mu + beta * xs + a * np.sqrt(s**2 + v_mu + v_beta * xs**2)
    tail = special.ndtr(-arg).mean(axis=1)
    return -sign * special.ndtri(np.maximum(tail, np.finfo(float).tiny))


def final_pairs_predictive(cal, test, fit_reference, regression=True, calibration_clusters=None, draws=DRAWS, stream=0):
    """Step 6 of the second stage: the final standardisation with the exact null law (*)."""
    cal, test = np.asarray(cal, float).reshape(-1, 2), np.asarray(test, float).reshape(-1, 2)
    n_cal, m = len(cal), len(test)
    if calibration_clusters is None:
        cal_cluster = np.arange(n_cal)
    else:
        _, cal_cluster = np.unique(np.asarray(calibration_clusters), return_inverse=True)
    clusters = np.r_[cal_cluster, (cal_cluster.max() + 1 if n_cal else 0) + np.arange(m)]
    both = np.vstack([cal, test])
    n_ref = len(both)
    out = np.empty_like(test)
    fit_c = fit_reference(both[:, 1], clusters)
    if fit_c["applied"]:
        t_c = (test[:, 1] - fit_c["mu"]) / math.sqrt(fit_c["s"] ** 2 + fit_c["v_mu"])
        out[:, 1] = predictive_score(t_c, None, table(n_ref, fit_reference, False, draws, stream))
    else:
        out[:, 1] = test[:, 1]
    beta, v_beta = 0.0, 0.0
    x, _ = rr.standardise_covariate(both[:, 1], fit_c)
    used = False
    if regression:
        slope = rr.fit_reference_regression(both[:, 0], both[:, 1], fit_c, clusters)
        if slope["applied"]:
            beta, v_beta, used = slope["beta"], float(slope["covariance"][1, 1]), True
    residual = both[:, 0] - beta * x
    fit_a = fit_reference(residual, clusters)
    if fit_a["applied"]:
        t_a = (residual[n_cal:] - fit_a["mu"]) / np.sqrt(fit_a["s"] ** 2 + fit_a["v_mu"] + v_beta * x[n_cal:] ** 2)
        out[:, 0] = predictive_score(t_a, x[n_cal:] if used else None, table(n_ref, fit_reference, used, draws, stream))
    else:
        out[:, 0] = residual[n_cal:]
    return out, {"fits": [dict(fit_a, beta=beta, v_beta=v_beta), fit_c]}
