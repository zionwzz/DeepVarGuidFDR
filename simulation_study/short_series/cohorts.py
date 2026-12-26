"""Settings and cohorts of the study with series of 12 and 24 epochs (Supplementary Section S5.5).

Two geometries: 168 calibration and 168 screened patients with 24 epochs and AR(1) coefficient 0.30, and 152 and
152 patients with 12 epochs and coefficient 0.25.  Innovations are Gaussian, t5 or drawn from a pool of standardised
residuals of the application (respiratory rate, oxygen saturation).  Calibration and screened cohorts have the same
composition.  Patient effects are a level shift a_i (response units) and a log-SD shift c_i:

    hom_null      no effects
    hom_sparse    10% of the patients have an effect of five standard errors, half in the level, half in the log SD
    het_*_null    every patient has effects drawn from a Gaussian law (typical patients differ), nobody is nonnull
    het_*_out     the same, and 5% of the patients lie six (level) or five (log SD) standard deviations of the law
                  from its centre; these are the nonnull patients

``setup`` puts the code of the application and of the simulations on the path and loads the pools.
"""
from __future__ import annotations

import math, sys
from pathlib import Path

import numpy as np

GEOMETRIES = {
    "epochs24": {"m": 168, "n": 24, "rho": 0.30, "sd0": 1.2},
    "epochs12": {"m": 152, "n": 12, "rho": 0.25, "sd0": 3.3},
}
LAWS = ("gauss", "t5", "pool_resp", "pool_o2sat")
SCENARIOS = ("hom_null", "hom_sparse", "het_mod_null", "het_strong_null", "het_mod_out", "het_strong_out")
HET = {"mod": (0.75, 0.25), "strong": (1.25, 0.40)}    # bulk SD of level effects (units of sd0), of log-SD effects
OUTLIER_SHARE, OUTLIER_LEVEL_K, OUTLIER_VOL_K = 0.05, 6.0, 5.0     # multiples of the bulk SDs
SPARSE_SHARE, SPARSE_K = 0.10, 5.0                                  # multiples of the standard errors
STATE = {}


def setup(package, pools):
    sys.path.insert(0, str(Path(package).resolve()))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from application import run_application as app
    from simulations.calibrated_slope import group_slope, joint_bh_penalties
    from simulations.simulation_base import NormalScoreCalibration, _prewhiten, exact_pairs
    from reference_fit import apply_reference, fit_reference
    STATE.update(app=app, group_slope=group_slope, penalties=joint_bh_penalties, NS=NormalScoreCalibration,
                 prewhiten=_prewhiten, exact_pairs=exact_pairs, fit=fit_reference, apply=apply_reference,
                 pools={})
    if pools:
        for path in sorted(Path(pools).glob("pool_*.npy")):
            STATE["pools"][path.stem] = np.load(path)


def standard_errors(g):
    se_a = g["sd0"] / math.sqrt(1 + (g["n"] - 1) * (1 - g["rho"]) / (1 + g["rho"]))
    se_c = 1 / math.sqrt(2 * (g["n"] - 1))
    return se_a, se_c


def effects(rng, scenario, g):
    """True effects of one cohort: (a, c, kind), kind in {'null', 'level', 'volatility'}."""
    m = g["m"]
    kind = np.array(["null"] * m, dtype=object)
    a, c = np.zeros(m), np.zeros(m)
    if scenario == "hom_null":
        return a, c, kind
    if scenario == "hom_sparse":
        se_a, se_c = standard_errors(g)
        out = rng.choice(m, size=int(round(SPARSE_SHARE * m)), replace=False)
        half = out.size // 2
        a[out[:half]] = rng.choice([-1.0, 1.0], half) * SPARSE_K * se_a
        kind[out[:half]] = "level"
        c[out[half:]] = rng.choice([-1.0, 1.0], out.size - half) * SPARSE_K * se_c
        kind[out[half:]] = "volatility"
        return a, c, kind
    _, strength, what = scenario.split("_")
    tau_a, tau_c = HET[strength][0] * g["sd0"], HET[strength][1]
    a, c = rng.normal(0, tau_a, m), rng.normal(0, tau_c, m)
    if what == "out":
        out = rng.choice(m, size=int(round(OUTLIER_SHARE * m)), replace=False)
        half = out.size // 2
        a[out[:half]] = rng.choice([-1.0, 1.0], half) * OUTLIER_LEVEL_K * tau_a
        kind[out[:half]] = "level"
        c[out[half:]] = rng.choice([-1.0, 1.0], out.size - half) * OUTLIER_VOL_K * tau_c
        kind[out[half:]] = "volatility"
    return a, c, kind


def innovations(rng, law, shape):
    if law == "gauss":
        return rng.normal(size=shape)
    if law == "t5":
        return rng.standard_t(5, shape) * math.sqrt(0.6)
    return rng.choice(STATE["pools"][law], size=shape)


def first_stage_pair(V, W, ns, exact_pairs):
    """The pair of level and scale scores after the first stage ``ns``."""
    level, scale, _ = exact_pairs(ns.transform(V), W)
    return np.c_[level, scale]
