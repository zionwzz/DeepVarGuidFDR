"""Trajectories, fitted population functions, first-stage calibration and pairs for the simulations.

Raw longitudinal trajectories with unequal lengths, AR(1) serial dependence, optional non-Gaussian innovations and
fitted (possibly biased or learned) population functions.  The first stage (``NormalScoreCalibration``) estimates the
innovation law from an independent calibration cohort and maps each whitened residual to a normal score; ``exact_pairs``
forms the pair of level and scale scores of a patient from whitened residuals.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy import special, stats



@dataclass(frozen=True)
class Cell:
    cell_id: str
    experiment: str
    m: int = 1000
    n_cal: int = 200
    lengths: tuple = (60, 80, 100, 120, 140)
    rho: float = 0.3                 # true AR(1) coefficient
    working_rho: str = "true"        # "true", "zero", or "estimated" (from calibration cohort)
    innovation: str = "gauss"        # gauss, t5, skew, contam
    pi0: float = 0.9
    pi0_cal: float = 0.9             # null fraction in the calibration cohort
    r: float = 1.0                   # signal strength on the boundary scale (Theorem 5)
    direction: str = "mixed3"        # mixed3 (level/scale/both), level, scale, both
    mean_bias: float = 0.0           # common fitted-mean error, in units of the innovation SD
    scale_bias: float = 0.0          # common relative error of the fitted SD
    patient_bias_sd: float = 0.0     # patient-specific mean error SD, in units of sd/sqrt(n_i)
    neural: bool = False
    m_tr: int = 160
    reps: int = 300


# ---------------------------------------------------------------------------
# Data generation
# ---------------------------------------------------------------------------

def _innovations(rng, kind, size):
    if kind == "gauss":
        return rng.standard_normal(size)
    if kind == "t5":
        return rng.standard_t(5, size) * math.sqrt(3 / 5)
    if kind == "skew":
        return (rng.chisquare(4, size) - 4) / math.sqrt(8)
    if kind == "contam":   # 95% N(0,1) + 5% N(0, 3^2), standardised
        z = rng.standard_normal(size)
        return np.where(rng.random(size) < .05, 3 * z, z) / math.sqrt(.95 + .05 * 9)
    raise ValueError(kind)


def innovation_cdf(kind, x):
    """CDF of the standardised innovation law (used by the known-law arm)."""
    if kind == "gauss":
        return special.ndtr(x)
    if kind == "t5":
        return stats.t.cdf(x / math.sqrt(3 / 5), 5)
    if kind == "skew":
        return stats.chi2.cdf(x * math.sqrt(8) + 4, 4)
    if kind == "contam":
        s = math.sqrt(.95 + .05 * 9)
        return .95 * special.ndtr(x * s) + .05 * special.ndtr(x * s / 3)
    raise ValueError(kind)


def known_law_scores(kind, v):
    u = np.clip(innovation_cdf(kind, v), 1e-16, 1 - 1e-16)
    return special.ndtri(u)


def _ar1(eta, rho):
    e = np.empty_like(eta)
    e[:, 0] = eta[:, 0]
    s = math.sqrt(1 - rho**2)
    for t in range(1, eta.shape[1]):
        e[:, t] = rho * e[:, t - 1] + s * eta[:, t]
    return e


def g_mu(X):
    x1, x2, x3 = X[..., 0], X[..., 1], X[..., 2]
    return 0.6 * x1 + 0.5 * np.tanh(2 * x2) + 0.3 * (x3**2 - 1)


def g_sigma(X):
    x1, x2, x3 = X[..., 0], X[..., 1], X[..., 2]
    return 0.25 * x1 * x2 + 0.15 * x3


class Neural:
    """Fitted population mean and standard deviation from two networks and the standardisation of their inputs."""
    def __init__(self, mean, scale, center, spread):
        self.mean, self.scale, self.center, self.spread = mean, scale, center, spread
    def predict(self, cohort):
        import torch
        X = ((cohort["X"].reshape(-1, 3)-self.center)/self.spread).astype("float32")
        with torch.no_grad():
            t = torch.from_numpy(X)
            mu = self.mean(t).numpy().ravel()
            logsd = 0.5*(self.scale(t).numpy().ravel()+1.2703628454614782)
        return mu.reshape(cohort["y"].shape), np.exp(np.clip(logsd.reshape(cohort["y"].shape), -5, 5))


def _covariates(rng, k, n):
    t = np.arange(n)
    phase = rng.uniform(0, 2 * np.pi, (k, 1))
    x1 = np.sin(2 * np.pi * t / 24 + phase)
    x2 = np.repeat(rng.uniform(-1, 1, (k, 1)), n, axis=1)
    x3 = _ar1(rng.standard_normal((k, n)), 0.8)
    return np.stack([x1, x2, x3], -1)


def cohort(cell, rng, size, null_frac):
    """Groups of equal-length patients: y, true effects, covariates."""
    n_i = rng.choice(np.asarray(cell.lengths), size)
    nonnull = rng.random(size) >= null_frac
    if cell.direction == "mixed3":
        typ = rng.integers(0, 3, size)
    else:
        typ = np.full(size, {"level": 0, "scale": 1, "both": 2}[cell.direction])
    groups = []
    logm = math.log(cell.m)
    for n in np.unique(n_i):
        idx = np.flatnonzero(n_i == n)
        k = idx.size
        X = _covariates(rng, k, n) if cell.neural else None
        gm = g_mu(X) if cell.neural else np.zeros((k, n))
        gs = g_sigma(X) if cell.neural else np.zeros((k, n))
        # boundary-scale effects: information for a uses the TRUE covariance
        info = _level_information(np.exp(gs), cell.rho)
        ra = np.where(typ[idx] == 0, cell.r, np.where(typ[idx] == 2, cell.r / 2, 0.0))
        rc = np.where(typ[idx] == 1, cell.r, np.where(typ[idx] == 2, cell.r / 2, 0.0))
        sgn = lambda: np.where(rng.random(k) < .5, -1., 1.)
        a = nonnull[idx] * sgn() * np.sqrt(2 * ra * logm / info)
        c = nonnull[idx] * sgn() * np.sqrt(rc * logm / (n - 1))
        e = _ar1(_innovations(rng, cell.innovation, (k, n)), cell.rho)
        y = gm + a[:, None] + np.exp(gs + c[:, None]) * e
        groups.append({"idx": idx, "n": int(n), "y": y, "X": X, "a": a, "c": c,
                       "nonnull": nonnull[idx], "typ": typ[idx]})
    return {"size": size, "groups": groups, "nonnull": nonnull, "typ": typ}


def _level_information(D, rho):
    """1' C^{-1} 1 for C = D R D with AR(1) R (D given as SDs, rows = patients)."""
    w = _prewhiten(1.0 / D, rho)
    return (w**2).sum(axis=1)


def _prewhiten(r, rho):
    """Innovation (Cholesky) whitening for AR(1) correlation; rows are patients."""
    if rho == 0:
        return r.copy()
    w = np.empty_like(r)
    w[:, 0] = r[:, 0]
    w[:, 1:] = (r[:, 1:] - rho * r[:, :-1]) / math.sqrt(1 - rho**2)
    return w


# ---------------------------------------------------------------------------
# Fitted nuisance
# ---------------------------------------------------------------------------

class Nuisance:
    """Fitted population mean / log-SD functions and working correlation."""

    def __init__(self, cell, fitted=None):
        self.cell = cell
        self.fitted = fitted     # (mean_model, scale_model) for the neural design
        self.rho_w = {"true": cell.rho, "zero": 0.0}.get(cell.working_rho, None)

    def mean_sd(self, g, rng=None):
        n, k = g["n"], g["idx"].size
        if self.cell.neural:
            Xf = g["X"].reshape(-1, 3)
            mu = self.fitted[0].predict(Xf).reshape(k, n)
            sd = np.exp(np.clip(self.fitted[1].predict(Xf).reshape(k, n), -5, 5))
        else:
            mu = np.full((k, n), self.cell.mean_bias)
            sd = np.full((k, n), 1.0 + self.cell.scale_bias)
        if self.cell.patient_bias_sd > 0:
            mu = mu + g["pbias"][:, None]
        return mu, sd


# ---------------------------------------------------------------------------
# Patient statistics
# ---------------------------------------------------------------------------

def whitened_residuals(co, nuis, rho_w):
    """Per group: v = W (y - mu_hat) / sd_hat (scientific anchors a0 = c0 = 0)."""
    out = []
    for g in co["groups"]:
        mu, sd = nuis.mean_sd(g)
        v = _prewhiten((g["y"] - mu) / sd, rho_w)
        w1 = _prewhiten(1.0 / sd, rho_w)
        out.append((g, v, w1))
    return out


def chi_normal_score(Q, nu):
    """Accurate Phi^{-1}(F_chi2(Q)) in both tails."""
    med = nu * (1 - 2 / (9 * nu))**3
    up = Q > med
    z = np.empty_like(Q)
    z[up] = -special.ndtri(np.clip(stats.chi2.sf(Q[up], nu), 1e-300, 1))
    z[~up] = special.ndtri(np.clip(stats.chi2.cdf(Q[~up], nu), 1e-300, 1))
    return z


def t_normal_score(T, nu):
    z = -special.ndtri(np.clip(stats.t.sf(np.abs(T), nu), 1e-300, .5))
    return np.sign(T) * z


def exact_pairs(v, w1):
    """Joint pair (Z_a^0, Z_c) and Student level score from whitened residuals."""
    info = (w1**2).sum(1)
    b = w1 / np.sqrt(info)[:, None]
    proj = (b * v).sum(1)
    Q = (v**2).sum(1) - proj**2
    nu = v.shape[1] - 1
    za0 = proj
    zc = chi_normal_score(Q, nu)
    T = proj / np.sqrt(Q / nu)
    return za0, zc, t_normal_score(T, nu)


class NormalScoreCalibration:
    """Common location/scale (medians over calibration patients) and shape
    (pooled patient-standardised residuals) of the whitened residual law."""

    def __init__(self, vlist):
        m_j, s_j, pool = [], [], []
        for v in vlist:
            med = np.median(v, axis=1)
            mad = 1.4826 * np.median(np.abs(v - med[:, None]), axis=1)
            m_j.append(med); s_j.append(mad)
            pool.append(((v - med[:, None]) / mad[:, None]).ravel())
        self.beta = float(np.median(np.concatenate(m_j)))
        self.sigma = float(np.median(np.concatenate(s_j)))
        self.pool = np.sort(np.concatenate(pool))
        N = self.pool.size
        self.u = (np.arange(1, N + 1) - 0.5) / N

    def transform(self, v):
        x = (v - self.beta) / self.sigma
        u = np.interp(x, self.pool, self.u, left=0.5 / self.pool.size,
                      right=1 - 0.5 / self.pool.size)
        return special.ndtri(u)


def estimate_rho(co_cal, nuis):
    """Median over calibration patients of the lag-1 autocorrelation of
    standardised residuals (robust to non-null calibration patients)."""
    acs = []
    for g in co_cal["groups"]:
        mu, sd = nuis.mean_sd(g)
        r = (g["y"] - mu) / sd
        r = r - r.mean(1, keepdims=True)
        acs.append((r[:, 1:] * r[:, :-1]).sum(1) / (r**2).sum(1))
    n_bar = np.mean([g["n"] for g in co_cal["groups"]])
    ac = float(np.median(np.concatenate(acs)))
    return min(0.95, max(-0.95, ac + (1 + 4 * ac) / n_bar))   # first-order bias correction


def _patient_bias(co, rng, sd):
    for g in co["groups"]:
        g["pbias"] = sd * rng.standard_normal(g["idx"].size) / math.sqrt(g["n"])


# ---------------------------------------------------------------------------
# One repetition
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Experiment grids
# ---------------------------------------------------------------------------
