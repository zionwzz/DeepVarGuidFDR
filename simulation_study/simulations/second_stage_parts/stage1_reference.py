"""First-stage estimates as the two-stage procedure uses them: working correlation and calibration constants
(Supplementary Section S4.1).

1. Working correlation (`rho_from_calibration`).  Every calibration patient's lag-one sample autocorrelation r_i is
   mapped through the inverse of  rho -> median of the lag-one autocorrelation of a Gaussian AR(1) series of the
   patient's length n_i  (mean removed, as in the estimate), and the median of the mapped values is used.  With
   equal lengths this is the correlation at which the sampling median of the autocorrelation equals the observed
   median.  The map is tabulated by simulation with a fixed seed.

2. Calibration constants (`ShrunkenCalibration`).  Before the residuals of the calibration patients are pooled,
   those of a patient are standardised by a centre and a spread.  With n residuals per patient, standardising by
   the patient's own median and normalised MAD gives the pooled law of (e - median) / MAD, which differs from the
   law of e by terms of order 1/n whatever the number of patients, while a screened patient's residuals are
   standardised by cohort constants.  The patient's constants are therefore shrunk towards the cohort's:

       centre_i = beta + B_a,i (median_i - beta),      log spread_i = log sigma + B_c,i (log MAD_i - log sigma),

   B = tau^2 / (tau^2 + v_i), v_i the sampling variance of the patient's constant (by simulation from the
   current pool, for the patient's length) and tau^2 = max(V - v, 0) the between-patient variance (V the
   squared normalised MAD of the patients' constants, v the median of the v_i).  If the patients do not differ
   beyond sampling error, B = 0 and the residuals are standardised by the cohort constants (exact for every
   length); if they differ a great deal, B is near one and each patient is standardised by its own constants.  A
   patient whose constant lies more than BAND standard deviations from the cohort's keeps its own constant.

Interface as simulations.simulation_base.NormalScoreCalibration: beta, sigma, pool, positions, cdf, transform.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import special

MAD_TO_SD = 1.4826
SEED = 20261129
BAND = 3.0               # patients further than this from the cohort (in SDs of a patient constant) keep their own constant
ROUNDS = 2               # the sampling variances are recomputed once from the updated pool
SIMULATED_SERIES = 5000  # per length, doubled by antithetic pairs
RHO_SERIES = 40_000
RHO_GRID = np.round(np.arange(-0.90, 0.951, 0.05), 2)
_RHO_TABLES = {}


# ---- working correlation -----------------------------------------------------------------------------

def _rho_table(n):
    """Median of the lag-one sample autocorrelation (series mean removed) of a Gaussian AR(1) series of length n."""
    if n not in _RHO_TABLES:
        eta = np.random.default_rng([SEED, n]).normal(size=(RHO_SERIES, n))
        medians = []
        for rho in RHO_GRID:
            e = np.empty_like(eta)
            e[:, 0] = eta[:, 0]
            c = math.sqrt(1 - rho * rho)
            for t in range(1, n):
                e[:, t] = rho * e[:, t - 1] + c * eta[:, t]
            e = e - e.mean(axis=1, keepdims=True)
            medians.append(float(np.median(np.sum(e[:, 1:] * e[:, :-1], axis=1) / np.sum(e * e, axis=1))))
        medians = np.maximum.accumulate(np.asarray(medians))            # nondecreasing in rho
        _RHO_TABLES[n] = medians
    return _RHO_TABLES[n]


def median_unbiased_rho(autocorrelations, lengths):
    """Median over patients of the autocorrelations mapped through the inverse median function of their length."""
    autocorrelations = np.asarray(autocorrelations, float)
    lengths = np.broadcast_to(np.asarray(lengths, int), autocorrelations.shape)
    mapped = np.empty_like(autocorrelations)
    for n in np.unique(lengths):
        pick = lengths == n
        mapped[pick] = np.interp(autocorrelations[pick], _rho_table(int(n)), RHO_GRID)
    return float(np.clip(np.median(mapped), RHO_GRID[0], RHO_GRID[-1]))


def rho_from_calibration(pats):
    """As application.run_application._rho_from_calibration, with the exact correction for the series length."""
    ac, lengths = [], []
    for p in pats:
        r = (p["y"] - p["mu"]) / p["sd"]
        r = r - r.mean()
        if r.size > 3 and np.sum(r**2) > 0:
            ac.append(np.sum(r[1:] * r[:-1]) / np.sum(r**2))
            lengths.append(r.size)
    return median_unbiased_rho(ac, lengths)


# ---- reference law -----------------------------------------------------------------------------------

def _robust_sd(x):
    return MAD_TO_SD * float(np.median(np.abs(x - np.median(x))))


def _positions(k):
    return (np.arange(1, k + 1) - 0.5) / k


class ShrunkenCalibration:
    """First-stage reference from calibration residuals standardised by shrunken patient constants."""

    def __init__(self, patients, band=BAND, rounds=ROUNDS):
        rows, med, mad = [], [], []
        self.n_degenerate = 0
        for values in patients:
            values = np.asarray(values, float).ravel()
            centre = float(np.median(values))
            spread = MAD_TO_SD * float(np.median(np.abs(values - centre)))
            if not (np.isfinite(spread) and spread > 0):
                self.n_degenerate += 1          # no spread: cannot be standardised
                continue
            rows.append(values); med.append(centre); mad.append(spread)
        if not rows:
            raise ValueError("no calibration patient with a positive spread")
        med, mad = np.asarray(med), np.asarray(mad)
        lengths = np.array([r.size for r in rows])
        self.n_patients = len(rows)
        self.beta, self.sigma = float(np.median(med)), float(np.median(mad))
        dev_a = (med - self.beta) / self.sigma              # level constants in cohort units
        dev_c = np.log(mad / self.sigma)                    # log-scale constants
        V_a, V_c = _robust_sd(dev_a) ** 2, _robust_sd(dev_c) ** 2
        pool = np.sort(np.concatenate([(r - m) / s for r, m, s in zip(rows, med, mad)]))      # pool with each patient's own constants
        uniform = {int(n): np.random.default_rng([SEED, 7, int(n)]).random((SIMULATED_SERIES, int(n))) for n in np.unique(lengths)}
        for _ in range(rounds):
            v_a, v_c = np.empty(len(rows)), np.empty(len(rows))
            for n, u in uniform.items():
                sample = np.interp(np.vstack([u, 1.0 - u]), _positions(pool.size), pool)
                m_s = np.median(sample, axis=1)
                s_s = MAD_TO_SD * np.median(np.abs(sample - m_s[:, None]), axis=1)
                pick = lengths == n
                v_a[pick] = (_robust_sd(m_s) / float(np.median(s_s))) ** 2
                v_c[pick] = _robust_sd(np.log(s_s[s_s > 0])) ** 2
            tau2_a, tau2_c = max(V_a - float(np.median(v_a)), 0.0), max(V_c - float(np.median(v_c)), 0.0)
            B_a, B_c = tau2_a / (tau2_a + v_a), tau2_c / (tau2_c + v_c)
            far_a = np.abs(dev_a) > band * np.sqrt(tau2_a + v_a)
            far_c = np.abs(dev_c) > band * np.sqrt(tau2_c + v_c)
            w_a, w_c = np.where(far_a, 1.0, B_a), np.where(far_c, 1.0, B_c)
            centre = self.beta + self.sigma * w_a * dev_a
            spread = self.sigma * np.exp(w_c * dev_c)
            pool = np.sort(np.concatenate([(r - m) / s for r, m, s in zip(rows, centre, spread)]))
        self.pool = pool
        self.positions = _positions(pool.size)
        self.report = {"B_a": float(np.median(B_a)), "B_c": float(np.median(B_c)), "tau_a": math.sqrt(tau2_a), "tau_c": math.sqrt(tau2_c),
                       "v_a": float(np.median(v_a)), "v_c": float(np.median(v_c)), "far_a": int(far_a.sum()), "far_c": int(far_c.sum())}

    def cdf(self, standardised):
        """Interpolated empirical distribution function, constant beyond the extreme positions."""
        return np.interp(np.asarray(standardised, float), self.pool, self.positions)

    def transform(self, v):
        """Normal scores of whitened residuals v: Phi^{-1}[F{(v - beta) / sigma}]."""
        return special.ndtri(self.cdf((np.asarray(v, float) - self.beta) / self.sigma))
