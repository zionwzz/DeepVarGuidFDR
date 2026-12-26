"""The reference routine with one linear term.

`fit_reference_regression(scores, covariate)` follows `simulations.two_stage.reference_fit` step by step, except that
the location of the fitted normal law is  mu + beta * x  instead of  mu,  x being a covariate of the same patient
(here: the patient's volatility coordinate, when the level coordinate is referred).

  1. Reference set: calibration units followed by screening patients.
  2. The covariate is centred and scaled by the location and scale of its own fitted reference (`covariate_fit`,
     a fit of the reference routine), and only patients whose covariate lies inside that reference's final window
     enter the fit.  Selecting on a covariate does not bias a regression on it, and it keeps patients with an
     extreme covariate from steering the slope.
  3. First window: the median of the scores plus or minus one normalised MAD (slope zero).  A normal law with
     location mu + beta x is fitted by maximum likelihood to the scores inside the window, the window being a
     truncation interval for each patient.
  4. The window is updated to  mu + beta x +/- 2 s  and the law refitted, at most ten times, stopping earlier when
     the location changes by less than 0.005 s, the slope by less than 0.005 s and the log scale by less than 0.005.
  5. Sandwich covariance of (mu, beta, log s): Hessian of the truncated log-likelihood, likelihood scores summed
     within clusters.
  6. Fewer than 20 scores in a window: not applied (the caller falls back on the routine without the term).

With beta fixed at zero the steps are those of the reference routine, applied to the patients inside the
covariate's window.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import optimize, special, stats

MAD_TO_SD = 1.4826
MIN_WINDOW_SCORES = 20
MAX_UPDATES = 10
HALF_WIDTH = 2.0
STABLE = 0.005
LOG_SCALE_BOUND = 1.5
SLOPE_BOUND = 5.0          # |beta| in units of (MAD of the scores) per unit of the standardised covariate


def _unit_scores(theta, z, x, lo, hi):
    """Log-likelihood contributions and gradients in (mu, beta, log s); lo, hi are the patients' truncation limits."""
    mu, beta, eta = float(theta[0]), float(theta[1]), float(theta[2])
    s = math.exp(eta)
    centre = mu + beta * x
    a, b = (lo - centre) / s, (hi - centre) / s
    mass = np.where(a > 0, special.ndtr(-a) - special.ndtr(-b), special.ndtr(b) - special.ndtr(a))
    mass = np.maximum(mass, 1e-300)
    pa, pb = stats.norm.pdf(a), stats.norm.pdf(b)
    u = (z - centre) / s
    loglik = -eta - 0.5 * u * u - 0.5 * math.log(2 * math.pi) - np.log(mass)
    d_mu = u / s + (pb - pa) / (s * mass)
    d_eta = -1.0 + u * u + (b * pb - a * pa) / mass
    return loglik, np.column_stack([d_mu, d_mu * x, d_eta])


def _fit(z, x, lo, hi, start, bounds):
    n = z.size

    def objective(theta):
        loglik, grad = _unit_scores(theta, z, x, lo, hi)
        return -loglik.sum() / n, -grad.sum(0) / n

    x0 = np.array([min(max(v, b[0]), b[1]) for v, b in zip(start, bounds)])
    result = optimize.minimize(objective, x0, jac=True, method="L-BFGS-B", bounds=bounds,
                               options={"ftol": 1e-15, "gtol": 1e-10, "maxiter": 1000})
    return tuple(float(v) for v in result.x)


def _sandwich(theta, z, x, cluster, lo, hi):
    _, grad = _unit_scores(theta, z, x, lo, hi)
    theta = np.asarray(theta, float)
    hessian = np.empty((3, 3))
    for k in range(3):
        step = np.zeros(3); step[k] = 1e-5
        up = _unit_scores(theta + step, z, x, lo, hi)[1].sum(0)
        down = _unit_scores(theta - step, z, x, lo, hi)[1].sum(0)
        hessian[:, k] = -(up - down) / 2e-5
    hessian = 0.5 * (hessian + hessian.T)
    _, index = np.unique(cluster, return_inverse=True)
    summed = np.zeros((index.max() + 1, 3))
    np.add.at(summed, index, grad)
    bread = np.linalg.inv(hessian)
    return bread @ (summed.T @ summed) @ bread


def standardise_covariate(covariate, covariate_fit):
    """(x, usable): the covariate in units of its own fitted reference, and which patients lie inside its window."""
    covariate = np.asarray(covariate, float)
    if covariate_fit.get("applied"):
        x = (covariate - covariate_fit["mu"]) / covariate_fit["s"]
        usable = (covariate >= covariate_fit["lo"]) & (covariate <= covariate_fit["hi"])
    else:
        median = float(np.median(covariate))
        mad = MAD_TO_SD * float(np.median(np.abs(covariate - median)))
        if not (np.isfinite(mad) and mad > 0):
            return np.zeros_like(covariate), np.zeros(covariate.size, bool)
        x = (covariate - median) / mad
        usable = np.abs(x) <= HALF_WIDTH
    return x, usable & np.isfinite(x)


def fit_reference_regression(scores, covariate, covariate_fit, clusters=None):
    """Reference for one coordinate with a linear term in the (standardised) covariate.  Returns a dict."""
    scores = np.asarray(scores, float)
    clusters = np.arange(scores.size) if clusters is None else np.asarray(clusters)
    x, usable = standardise_covariate(covariate, covariate_fit)
    median = float(np.median(scores))
    mad = MAD_TO_SD * float(np.median(np.abs(scores - median)))
    fit = {"applied": False, "n_reference": int(scores.size), "median": median, "mad": mad, "mu": float("nan"),
           "beta": float("nan"), "s": float("nan"), "df": float("nan"), "updates": 0, "capped": False, "n_window": 0}
    if not (np.isfinite(mad) and mad > 0) or usable.sum() < MIN_WINDOW_SCORES:
        return fit
    log_mad = math.log(mad)
    bounds = [(median - 10 * mad, median + 10 * mad), (-SLOPE_BOUND * mad, SLOPE_BOUND * mad),
              (log_mad - LOG_SCALE_BOUND, log_mad + LOG_SCALE_BOUND)]
    lo, hi = np.full(scores.size, median - mad), np.full(scores.size, median + mad)
    inside = usable & (scores >= lo) & (scores <= hi)
    fit["n_window"] = int(inside.sum())
    if fit["n_window"] < MIN_WINDOW_SCORES:
        return fit
    mu, beta, eta = _fit(scores[inside], x[inside], lo[inside], hi[inside], (median, 0.0, log_mad), bounds)
    stable = False
    for update in range(1, MAX_UPDATES + 1):
        s = math.exp(eta)
        centre = mu + beta * x
        lo, hi = centre - HALF_WIDTH * s, centre + HALF_WIDTH * s
        inside = usable & (scores >= lo) & (scores <= hi)
        fit["n_window"] = int(inside.sum())
        fit["updates"] = update
        if fit["n_window"] < MIN_WINDOW_SCORES:
            return fit
        new = _fit(scores[inside], x[inside], lo[inside], hi[inside], (mu, beta, eta), bounds)
        scale = math.exp(new[2])
        stable = (abs(new[0] - mu) < STABLE * scale and abs(new[1] - beta) < STABLE * scale and abs(new[2] - eta) < STABLE)
        mu, beta, eta = new
        if stable:
            break
    fit["capped"] = not stable
    covariance = _sandwich((mu, beta, eta), scores[inside], x[inside], clusters[inside], lo[inside], hi[inside])
    if not (np.all(np.isfinite(covariance)) and covariance[0, 0] >= 0 and covariance[1, 1] >= 0 and covariance[2, 2] > 0):
        return fit
    fit.update(applied=True, mu=mu, beta=beta, s=math.exp(eta), covariance=covariance, v_log_s=float(covariance[2, 2]),
               df=1.0 / (2.0 * float(covariance[2, 2])))
    return fit


def _student_normal_score(x, df):
    x = np.asarray(x, float)
    lower = x <= 0
    return np.where(lower, special.ndtri_exp(stats.t.logcdf(np.where(lower, x, 0.0), df)),
                    -special.ndtri_exp(stats.t.logsf(np.where(lower, 0.0, x), df)))
