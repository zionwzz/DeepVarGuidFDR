"""The reference routine, and the score-scale reference.

The scores of a reference set of patients (calibration units, then screened patients) are close to Gaussian with a
location and scale shared by null patients.  The reference routine (``reference_fit``) estimates this location and
scale by truncated-normal maximum likelihood on a central window of the scores, which is updated at most MAX_UPDATES
times.  Scores outside the window do not enter the likelihood, so nonnull patients with large scores do not inflate
the fitted scale.  The variances of the fit come from a patient-clustered sandwich estimate.  The second stage of the
paper uses the routine for the law of offsets and for the final standardisation.

``refer`` standardises a score by a fit and refers it to a Student-t law whose degrees of freedom come from the
variance of the fitted log scale.  ``score_scale_pairs`` does this for the two coordinates of first-stage pairs: the
score-scale reference, which the paper reports beside the two-stage procedure.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import optimize, special

from simulations import core

C_START = 1.0        # half-width of the first window, in normalised MADs around the median
C_WINDOW = 2.0       # half-width of every later window, in fitted standard deviations
MAX_UPDATES = 10     # window updates after the first fit
TOLERANCE = 5e-3     # stop when location (in SDs) and log scale change by less than this
MIN_WINDOW = 20      # fewer scores than this in a window: the stage is skipped for the coordinate
_SQRT2PI = math.sqrt(2 * math.pi)


def _negative_loglik_parts(x, lo, hi, mu, log_s):
    """Observation-level negative log-likelihood and score of a normal law truncated to [lo, hi]."""
    s = math.exp(log_s)
    a, b = (lo - mu) / s, (hi - mu) / s
    mass = special.ndtr(b) - special.ndtr(a)
    pa, pb = math.exp(-.5 * a * a) / _SQRT2PI, math.exp(-.5 * b * b) / _SQRT2PI
    r = (x - mu) / s
    nll = log_s + .5 * r * r + math.log(mass)
    d_mu = -r / s - (pb - pa) / (s * mass)
    d_log_s = 1 - r * r - (b * pb - a * pa) / mass
    return nll, np.c_[d_mu, d_log_s]


def truncated_normal_fit(z, window, cluster=None):
    """Maximum-likelihood normal fit to the scores inside ``window``.

    Returns the location ``mu``, scale ``s`` and patient-clustered sandwich
    variances of ``mu`` and ``log s``.  ``cluster`` labels scores from the same
    patient (several blocks of one calibration trajectory).
    """
    z = np.asarray(z, dtype=float)
    lo, hi = float(window[0]), float(window[1])
    median = float(np.median(z))
    scale0 = float(1.4826 * np.median(np.abs(z - median)))
    keep = (z >= lo) & (z <= hi)
    x = z[keep]
    labels = np.arange(z.size)[keep] if cluster is None else np.asarray(cluster)[keep]
    if x.size < MIN_WINDOW or not scale0 > 0:
        return {"mu": 0.0, "s": 1.0, "var_mu": 0.0, "var_logs": 0.0, "n_window": int(x.size),
                "lo": lo, "hi": hi, "converged": False, "skipped": True}

    def objective(p):
        nll, grad = _negative_loglik_parts(x, lo, hi, p[0], p[1])
        return nll.sum(), grad.sum(0)

    start = np.array([min(max(median, lo), hi), math.log(scale0)])
    result = optimize.minimize(objective, start, jac=True, method="L-BFGS-B",
                               bounds=[(lo, hi), (math.log(scale0) - 1.5, math.log(scale0) + 1.5)])
    mu, log_s = result.x
    hessian = np.empty((2, 2))
    step = 1e-4
    for j in range(2):
        e = np.zeros(2)
        e[j] = step
        hessian[:, j] = (objective(result.x + e)[1] - objective(result.x - e)[1]) / (2 * step)
    hessian = .5 * (hessian + hessian.T)
    _, grad = _negative_loglik_parts(x, lo, hi, mu, log_s)
    order = np.argsort(labels, kind="stable")
    _, first = np.unique(labels[order], return_index=True)
    sums = np.add.reduceat(grad[order], first, axis=0)
    try:
        inverse = np.linalg.inv(hessian)
        cov = inverse @ (sums.T @ sums) @ inverse
        var_mu, var_logs = float(cov[0, 0]), float(cov[1, 1])
    except np.linalg.LinAlgError:
        var_mu = var_logs = float("inf")
    return {"mu": float(mu), "s": float(math.exp(log_s)), "var_mu": var_mu, "var_logs": var_logs,
            "n_window": int(x.size), "lo": lo, "hi": hi, "converged": bool(result.success), "skipped": False}


def reference_fit(z, cluster=None, c_start=C_START, c=C_WINDOW, max_updates=MAX_UPDATES, tol=TOLERANCE):
    """Central-window Gaussian reference for one coordinate.

    The first window is the median plus or minus ``c_start`` normalised MADs.
    Each later window is the current location plus or minus ``c`` fitted
    standard deviations, until the fit stabilises.
    """
    z = np.asarray(z, dtype=float)
    median = float(np.median(z))
    scale0 = float(1.4826 * np.median(np.abs(z - median)))
    fit = truncated_normal_fit(z, (median - c_start * scale0, median + c_start * scale0), cluster)
    updates = 0
    while not fit["skipped"] and updates < max_updates:
        new = truncated_normal_fit(z, (fit["mu"] - c * fit["s"], fit["mu"] + c * fit["s"]), cluster)
        updates += 1
        if new["skipped"]:
            fit = new
            break
        stable = (abs(new["mu"] - fit["mu"]) < tol * fit["s"]
                  and abs(math.log(new["s"] / fit["s"])) < tol)
        fit = new
        if stable:
            break
    fit["updates"] = updates
    return fit


def refer(z, fit):
    """Refer scores to a fitted reference, with a Student-t allowance for its estimation."""
    z = np.asarray(z, dtype=float)
    if fit.get("skipped"):
        return z.copy()
    if fit["var_logs"] > 0 and math.isfinite(fit["var_logs"]) and math.isfinite(fit["var_mu"]):
        t = (z - fit["mu"]) / math.sqrt(fit["s"]**2 + fit["var_mu"])
        return core.signed_t_to_normal(t, 1 / (2 * fit["var_logs"]))
    return (z - fit["mu"]) / fit["s"]


class PatientReference:
    """Second-stage calibration of first-stage pairs.

    Parameters
    ----------
    reference_pairs : array (K, 2)
        First-stage pairs of the reference set (calibration units followed by
        screening patients in the recommended procedure).
    cluster : array (K,), optional
        Patient label of each reference unit.
    """

    def __init__(self, reference_pairs, cluster=None):
        reference_pairs = np.asarray(reference_pairs, dtype=float)
        self.fits = [reference_fit(reference_pairs[:, k], cluster) for k in range(2)]

    def transform(self, pairs):
        pairs = np.asarray(pairs, dtype=float)
        return np.column_stack([refer(pairs[:, k], self.fits[k]) for k in range(2)])

    def summary(self):
        out = {}
        for name, fit in zip(("a", "c"), self.fits):
            df = 1 / (2 * fit["var_logs"]) if fit["var_logs"] > 0 and math.isfinite(fit["var_logs"]) else float("nan")
            out.update({f"ref_mu_{name}": fit["mu"], f"ref_s_{name}": fit["s"], f"ref_df_{name}": df,
                        f"ref_n_{name}": fit["n_window"], f"ref_updates_{name}": fit.get("updates", 0)})
        return out


def score_scale_pairs(calibration_pairs, screening_pairs, calibration_cluster=None):
    """Recommended second stage: reference set = calibration units and screening patients."""
    calibration_pairs = np.asarray(calibration_pairs, dtype=float)
    screening_pairs = np.asarray(screening_pairs, dtype=float)
    if calibration_cluster is None:
        calibration_cluster = np.arange(len(calibration_pairs))
    calibration_cluster = np.asarray(calibration_cluster)
    offset = (int(calibration_cluster.max()) + 1) if len(calibration_cluster) else 0
    cluster = np.r_[calibration_cluster, offset + np.arange(len(screening_pairs))]
    reference = PatientReference(np.r_[calibration_pairs, screening_pairs], cluster)
    return reference.transform(screening_pairs), reference
