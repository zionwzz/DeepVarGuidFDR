"""The second stage for cohorts whose series have different lengths.

The procedure is that of ``second_stage_parts/`` (calibration constants and working correlation of
``stage1_reference.py``, pairs of ``rosenblatt_pairs.py``, final standardisation of ``predictive_reference.py``).
Those modules take the whitened residuals of all patients as one rectangular array.  Here the series of a cohort are
written into arrays padded with zeros, and a pivot object evaluates every patient on its own epochs with the
chi-square table of its own length.  With equal lengths the result is that of the unpadded code.

    second_stage_pairs(cal_parts, scr_parts)   ->   two-stage pairs of the screening patients, their first-stage pairs
                                                    with the calibration constants of the second stage, diagnostics

``cal_parts`` and ``scr_parts`` are the lists (group, v, w) of ``simulation_base.whitened_residuals``.
Group SLOPE and BH are applied to the two-stage pairs at the working level WORKING * q (0.9 q).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
from scipy import special, stats

HERE = Path(__file__).resolve().parent
os.environ.setdefault("PREDICTIVE_CACHE", str(HERE / "results" / "reference_tables"))
sys.path.insert(0, str(HERE / "second_stage_parts"))
import integrated_stage as ist              # noqa: E402
import rosenblatt_pairs as rp              # noqa: E402
import predictive_reference as pr           # noqa: E402
import stage1_reference as s1               # noqa: E402
from reference_fit import fit_reference    # noqa: E402
from simulations import core                # noqa: E402
from simulations import simulation_base as sb   # noqa: E402
from simulations.calibrated_slope import group_slope, joint_bh_penalties   # noqa: E402

WORKING = 0.9            # group SLOPE and BH are run on the two-stage pairs at WORKING * q
CHUNK = 4_000_000        # normal scores per block of patients in one evaluation of a pivot


class AnalyticCalibration:
    """No first stage: the identity in the interface of a first-stage calibration (second stage on the analytic pair)."""
    beta, sigma, identity = 0.0, 1.0, True

    def __init__(self, limit=37.0):
        self.pool = np.array([-limit, limit])

    def cdf(self, standardised):
        return special.ndtr(np.asarray(standardised, float))

    def transform(self, v):
        return np.asarray(v, float)


class PaddedPivot(rp.Pivot):
    """The pivots of ``rosenblatt_pairs.Pivot`` for patients with series of different lengths.

    Arrays are patients by epochs of the longest series; a patient's level direction is zero beyond its own length.
    Every evaluation is made on the patient's own epochs, in blocks of patients of one length.
    """

    def __init__(self, ns, lengths):
        lengths = np.asarray(lengths, int)
        super().__init__(ns, int(lengths.max()))
        if getattr(ns, "identity", False):
            self.table = np.linspace(self.lo, self.hi, ist.TABLE_POINTS)       # normal score = the residual itself
        self.chi_tables = {}
        for n in np.unique(lengths):
            nu = int(n) - 1
            q_max = float(stats.chi2.isf(1e-90, nu))
            q = q_max * self.u_grid**2
            with np.errstate(divide="ignore"):
                ll, lu = stats.chi2.logcdf(q, nu), stats.chi2.logsf(q, nu)
            lower = ll <= lu
            z = np.where(lower, special.ndtri_exp(np.where(lower, ll, -1.0)), -special.ndtri_exp(np.where(lower, -1.0, lu)))
            scores = np.clip(np.nan_to_num(z, nan=-ist.Z_CAP, neginf=-ist.Z_CAP, posinf=ist.Z_CAP), -ist.Z_CAP, ist.Z_CAP)
            self.chi_tables[nu] = (q_max, scores, ist.oracle_vol_slope(nu))

    @staticmethod
    def _blocks(Wbar, width):
        """Blocks of rows of one series length n, each with at most CHUNK scores: (rows, n)."""
        n_row = (Wbar != 0).sum(axis=1)
        for n in np.unique(n_row):
            rows = np.flatnonzero(n_row == n)
            step = max(1, int(CHUNK // max(1, width * int(n))))
            for k in range(0, rows.size, step):
                yield rows[k:k + step], int(n)

    def level(self, X0, Wbar, D, shrink=None):
        out = np.empty(D.shape)
        for rows, n in self._blocks(Wbar, D.shape[1]):
            out[rows] = super().level(X0[rows, :n], Wbar[rows, :n], D[rows], None if shrink is None else shrink[rows])
        return out

    def volatility(self, R0, Wbar, C, keep=None):
        out = np.empty(C.shape)
        for rows, n in self._blocks(Wbar, C.shape[1]):
            q_max, table, _ = self.chi_tables[n - 1]
            x = R0[rows, None, :n] * np.exp(-C[rows])[:, :, None]
            if keep is not None:
                x = x + keep[rows, None, :n]
            s = self.scores(x)
            lev = np.einsum("mgn,mn->mg", s, Wbar[rows, :n])
            quad = np.maximum(np.einsum("mgn,mgn->mg", s, s) - lev * lev, 0.0)
            out[rows] = np.interp(np.sqrt(np.clip(quad, 0.0, q_max) / q_max), self.u_grid, table)
        return out

    def vol_slope(self, R0, Wbar, c, keep=None):
        nu = (Wbar != 0).sum(axis=1) - 1
        h = ist.VOL_STEP / np.array([self.chi_tables[int(v)][2] for v in nu])
        z = self.volatility(R0, Wbar, np.c_[c - h, c + h], keep)
        return (z[:, 0] - z[:, 1]) / (2.0 * h)


def padded_exact_pairs(xi, W):
    """``simulation_base.exact_pairs`` for padded arrays: every patient on its own epochs."""
    xi, W = np.atleast_2d(np.asarray(xi, float)), np.atleast_2d(np.asarray(W, float))
    n_row = (W != 0).sum(axis=1)
    a, c, t = np.empty(len(W)), np.empty(len(W)), np.empty(len(W))
    for n in np.unique(n_row):
        rows = n_row == n
        a[rows], c[rows], t[rows] = sb.exact_pairs(xi[rows, :n], W[rows, :n])
    return a, c, t


def pad(parts, width=None):
    """Padded residuals and level directions in cohort order, and the series lengths."""
    size = sum(g["idx"].size for g, _, _ in parts)
    width = width or max(v.shape[1] for _, v, _ in parts)
    V, W, lengths = np.zeros((size, width)), np.zeros((size, width)), np.empty(size, int)
    for g, v, w in parts:
        assert np.all(w != 0), "a level direction is zero inside a series"
        V[g["idx"], :v.shape[1]], W[g["idx"], :w.shape[1]], lengths[g["idx"]] = v, w, v.shape[1]
    return V, W, lengths


def second_stage_pairs(cal_parts, scr_parts, analytic=False, natural=True):
    """Two-stage pairs of the screening patients.

    Returns (two-stage pairs, first-stage pairs with the calibration constants of the second stage, diagnostics).  With ``analytic`` the first
    stage is left out (second stage on the analytic pair) and the middle value is the analytic pair.
    The law of typical patients is that of the effects themselves (level in units of the fitted SD, log SD), so a
    patient's level root is brought to the unit of a series of median length; ``natural=False`` leaves the roots in
    units of each patient's own sampling error (the two agree when all series have one length).
    """
    width = max(max(v.shape[1] for _, v, _ in cal_parts), max(v.shape[1] for _, v, _ in scr_parts))
    Vc, Wc, nc = pad(cal_parts, width)
    Vt, Wt, nt = pad(scr_parts, width)
    ns = AnalyticCalibration() if analytic else s1.ShrunkenCalibration([Vc[i, :nc[i]] for i in range(len(Vc))])
    lengths = np.r_[nc, nt]
    pv = PaddedPivot(ns, lengths)
    unit = np.sqrt(np.median(lengths) / lengths) if natural else None     # level effects per fitted SD, not per sampling error
    rc, rt, info = rp.rosenblatt_pairs(Vc, Wc, Vt, Wt, ns, fit_reference, padded_exact_pairs, pv=pv, details=True, unit=unit)
    final, refs = pr.final_pairs_predictive(rc, rt, fit_reference)
    a, c, _ = padded_exact_pairs(ns.transform(Vt), Wt)
    diag, p = {}, info["prelim"]
    for k, name in enumerate(("a", "c")):                       # the reference routine on the linear scores
        fit = fit_reference(info["linear"][:, k])
        diag.update({f"ref_mu_{name}": fit["mu"], f"ref_s_{name}": fit["s"], f"ref_df_{name}": fit["df"],
                     f"ref_n_{name}": fit["n_window"], f"ref_updates_{name}": fit["updates"]})
    diag.update(stage2_tau_a=p["a"]["tau"], stage2_tau_c=p["c"]["tau"], stage2_tau_mix=p["c"]["tau_mix"],
                stage2_integrated_a=float(p["a"]["integrated"]), stage2_integrated_c=float(p["c"]["integrated"]),
                stage2_r=p["a"].get("r", 0.0), stage2_final_s_a=refs["fits"][0]["s"], stage2_final_s_c=refs["fits"][1]["s"],
                stage2_beta=refs["fits"][0].get("beta", float("nan")))
    if not analytic:
        diag.update(stage2_B_a=ns.report["B_a"], stage2_B_c=ns.report["B_c"])
    return final, np.c_[a, c], diag


def score_arms(arms, truth, common, qs, working=None, extra=None):
    """Group SLOPE and BH decisions for every arm at the nominal levels; an arm named in ``working`` is run at that fraction of q.

    ``extra`` (optional) maps a selection to further columns."""
    working, rows = working or {}, []
    for q in qs:
        for name, pair in arms.items():
            level = q * working.get(name, 1.0)
            lam = joint_bh_penalties(len(truth), level)
            selections = {"GS": np.linalg.norm(group_slope(pair, lam), axis=1) > 0,
                          "BH": core.adjust(np.exp(-.5 * np.square(pair).sum(1)), level, "BH")}
            for method, selected in selections.items():
                rows.append({**common, "q": q, "calibration": name, "method": method, **core.metrics(selected, truth),
                             **(extra(selected) if extra else {})})
    return rows


def warm_tables(sizes):
    """Tables of the exact reference law for the given sizes of the reference set (computed once, kept on disk)."""
    for n_ref in sizes:
        for regression in (False, True):
            pr.table(int(n_ref), fit_reference, regression)
