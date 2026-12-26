"""The two pivots of the second stage, their roots and their slopes.

A first-stage coordinate is a pivot.  For a hypothesised offset theta of one patient, Z(theta) is the first-stage
coordinate recomputed after theta has been removed from that patient's residuals; at the true offset it is standard
normal.  A first-stage normal score is not a linear function of the patient's offset: it is bounded by the extreme
plotting position of the calibration pool and flattens long before.  The root of the pivot, the offset at which the
coordinate is zero, is close to linear in the offset, and the second stage works with roots.

Offsets in score units:
    level        delta = rho_a * |w| a / sigma       (a in response units; |w| a / sigma is the oracle score)
    volatility   delta = k_c * c                     (c a shift of the log SD)
rho_a and k_c are the medians over the reference patients of the pivot's slope at its root.

Level pivot:       Z_a(d)  = first-stage level score of residuals with the level d removed (log SD at its anchor).
Volatility pivot:  Z_c(c)  = first-stage volatility score after the patient's residuals have been shrunk by exp(-c)
                             about the patient's own level root.  The level itself is not rescaled: it stays where
                             it is if the first-stage level score is at most Z_ANCHOR in absolute value (so that
                             at c = 0 the pivot is the first-stage volatility score, exactly), and is otherwise
                             pulled back to the level at which the level score is +-Z_ANCHOR.  A large level offset
                             would otherwise compress the normal scores and leak into the volatility score.
"""
from __future__ import annotations


import numpy as np
from scipy import special, stats

TABLE_POINTS = 400_001      # resolution of the normal-score table over the range of the pool
Q_POINTS = 60_001           # resolution of the table for the normal score of the quadratic form
Z_CAP = 38.0                # normal scores beyond this are not representable
BISECTIONS = 60
LEVEL_STEP = 0.25           # finite-difference half-step for the level slope (oracle score units)
VOL_STEP = 0.25             # the same for the volatility slope, in units of 1 / (oracle slope)
C_RANGE = 12.0              # log-SD roots are searched in [-C_RANGE, C_RANGE]
GAUSS_L, GAUSS_STEP = 10.0, 0.2      # grid in standard units of G
LOCAL_L, LOCAL_STEP = 9.0, 0.2       # grid around the root of the pivot, in units of its transition width
Z_ANCHOR = 3.0              # level scores beyond this are pulled back to it before the volatility pivot is formed


def oracle_vol_slope(nu):
    """|d/dc| of Phi^{-1}{F_chi2_nu(median * exp(2c))} at c = 0."""
    med = stats.chi2.ppf(0.5, nu)
    return 2.0 * med * stats.chi2.pdf(med, nu) / stats.norm.pdf(0.0)


class Pivot:
    """Tables for the two first-stage transforms and the two pivots built on them."""

    def __init__(self, ns, n_epochs):
        self.beta, self.sigma = float(ns.beta), float(ns.sigma)
        self.lo, self.hi = float(ns.pool[0]), float(ns.pool[-1])
        grid = np.linspace(self.lo, self.hi, TABLE_POINTS)
        self.table = special.ndtri(ns.cdf(grid))
        self.inv_step = (TABLE_POINTS - 1) / (self.hi - self.lo)
        self.nu = int(n_epochs) - 1
        self.q_max = float(stats.chi2.isf(1e-90, self.nu))
        self.u_grid = np.linspace(0.0, 1.0, Q_POINTS)
        q = self.q_max * self.u_grid**2
        with np.errstate(divide="ignore"):
            ll, lu = stats.chi2.logcdf(q, self.nu), stats.chi2.logsf(q, self.nu)
        lower = ll <= lu
        z = np.where(lower, special.ndtri_exp(np.where(lower, ll, -1.0)), -special.ndtri_exp(np.where(lower, -1.0, lu)))
        self.q_scores = np.clip(np.nan_to_num(z, nan=-Z_CAP, neginf=-Z_CAP, posinf=Z_CAP), -Z_CAP, Z_CAP)
        self.k_nu = oracle_vol_slope(self.nu)

    # ---- transforms -------------------------------------------------------------------------
    def scores(self, x):
        """Normal scores of residuals x given in pool units, (v - beta) / sigma."""
        t = np.clip((x - self.lo) * self.inv_step, 0.0, TABLE_POINTS - 1.0)
        k = np.minimum(t.astype(np.int64), TABLE_POINTS - 2)
        f = t - k
        return self.table[k] * (1.0 - f) + self.table[k + 1] * f

    def chi(self, quad):
        return np.interp(np.sqrt(np.clip(quad, 0.0, self.q_max) / self.q_max), self.u_grid, self.q_scores)

    # ---- pivots ------------------------------------------------------------------------------
    def level(self, X0, Wbar, D, shrink=None):
        """Z_a at level hypotheses D (patients by candidates, oracle score units).

        shrink (one value per patient, optional): the residuals with the hypothesised level removed are
        multiplied by it before they are scored (a hypothesised log SD c corresponds to shrink = exp(-c)).
        """
        x = X0[:, None, :] - D[:, :, None] * Wbar[:, None, :]
        if shrink is not None:
            x = x * shrink[:, None, None]
        return np.einsum("mgn,mn->mg", self.scores(x), Wbar)

    def volatility(self, R0, Wbar, C, keep=None):
        """Z_c at log-SD hypotheses C (patients by candidates).

        R0 are residuals with a level removed; they are shrunk by exp(-C) about zero.  keep (patients by
        epochs, optional) is a level that is put back unshrunk, so that only the spread is rescaled.
        """
        x = R0[:, None, :] * np.exp(-C)[:, :, None]
        if keep is not None:
            x = x + keep[:, None, :]
        s = self.scores(x)
        lev = np.einsum("mgn,mn->mg", s, Wbar)
        quad = np.maximum(np.einsum("mgn,mgn->mg", s, s) - lev * lev, 0.0)
        return self.chi(quad)

    # ---- roots and slopes --------------------------------------------------------------------
    def level_root(self, X0, Wbar, target=None):
        """d with Z_a(d) = target (default 0); Z_a is nonincreasing in d."""
        m = X0.shape[0]
        target = np.zeros(m) if target is None else np.broadcast_to(np.asarray(target, float), (m,))
        aw = np.abs(Wbar)
        wmin = np.min(np.where(aw > 1e-9, aw, np.inf), axis=1)
        span = np.max(np.abs(X0), axis=1) + max(abs(self.lo), abs(self.hi))
        hi = span / wmin + 1.0
        lo = -hi
        for _ in range(BISECTIONS):
            mid = 0.5 * (lo + hi)
            above = self.level(X0, Wbar, mid[:, None])[:, 0] > target      # root lies to the right
            lo, hi = np.where(above, mid, lo), np.where(above, hi, mid)
        return 0.5 * (lo + hi)

    def level_slope(self, X0, Wbar, d):
        z = self.level(X0, Wbar, np.c_[d - LEVEL_STEP, d + LEVEL_STEP])
        return (z[:, 0] - z[:, 1]) / (2.0 * LEVEL_STEP)

    def vol_root(self, R0, Wbar, keep=None):
        m = R0.shape[0]
        lo, hi = np.full(m, -C_RANGE), np.full(m, C_RANGE)
        for _ in range(BISECTIONS):
            mid = 0.5 * (lo + hi)
            above = self.volatility(R0, Wbar, mid[:, None], keep)[:, 0] > 0.0
            lo, hi = np.where(above, mid, lo), np.where(above, hi, mid)
        return 0.5 * (lo + hi)

    def vol_slope(self, R0, Wbar, c, keep=None):
        h = VOL_STEP / self.k_nu
        z = self.volatility(R0, Wbar, np.c_[c - h, c + h], keep)
        return (z[:, 0] - z[:, 1]) / (2.0 * h)


def patient_arrays(V, W, ns):
    """Residuals in pool units and unit-norm level directions."""
    V, W = np.atleast_2d(np.asarray(V, float)), np.atleast_2d(np.asarray(W, float))
    return (V - ns.beta) / ns.sigma, W / np.linalg.norm(W, axis=1, keepdims=True)


def _mass(a, b):
    """Phi(b) - Phi(a) for a <= b, in the tail where the difference is accurate."""
    return np.where(a > 0, special.ndtr(-a) - special.ndtr(-b), special.ndtr(b) - special.ndtr(a))


# ---- comparison variant: first-stage level score continued beyond Z0, equation (10) unchanged ------
