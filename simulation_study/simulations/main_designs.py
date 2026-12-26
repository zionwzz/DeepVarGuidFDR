"""Designs of the main simulation study: experiments R, G, S, K and N, with signals of strength r = 2 unless stated.

Experiments
  R  performance and robustness  13 rows with nonnull patients and 2 all-null rows
  G  signal strength             4 conditions x 6 strengths
  S  cohort sizes                3 conditions x 3 sizes
  K  calibration contamination   clean control and 4 patterns x 3 fractions
  N  neural training sizes       3 regimes x 5 training sizes

The module gives the cells and their random streams, the cohorts, the benchmark pair and the SiLU networks of
experiment N.  ``main_study`` runs these experiments and adds experiment H.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, replace
import math

import numpy as np

from simulations import core, simulation_base as sb

STREAMS = core.SeedWords((2129362661, 2340514113, 2320084178, 4139904215))
QS = (0.05, 0.10)
EXPERIMENTS = ("R", "G", "S", "K", "N")
BATCH = {"R": 50, "G": 50, "S": 50, "K": 50, "N": 10}
LENGTHS = (100, 150, 200, 300, 400)
SHORT, LONG = (60, 80, 100, 120, 140), (300, 350, 400, 450, 500)


# ---------------------------------------------------------------------------
# Designs
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Design:
    cell_id: str
    experiment: str
    reps: int = 500
    m: int = 1000                  # screening patients
    N: int = 200                   # calibration patients
    lengths: tuple = LENGTHS       # series lengths, drawn with equal probability
    rho: float = 0.3               # true AR(1) coefficient
    working_rho: str = "true"      # "true", "zero" (ignored) or "estimated" (from the calibration cohort)
    innovation: str = "gauss"      # gauss, t5, skew, contam
    pi0: float = 0.9               # null fraction of the screening cohort
    r: float = 2.0                 # signal strength on the scale of the boundary theorem
    mean_bias: float = 0.0         # common fitted-mean error, in innovation standard deviations
    scale_bias: float = 0.0        # common relative error of the fitted standard deviation
    patient_bias_sd: float = 0.0   # patient-specific mean error, standard deviation in units of n_i^{-1/2}
    cal_fraction: float = 0.1      # nonnull fraction of the calibration cohort
    cal_direction: str = "mixed3"  # mixed3 (level, scale or both), level, scale, both
    cal_positive: float = 0.5      # share of positive signs among nonnull calibration patients
    m_tr: int = 0                  # training patients (experiment N)
    regime: str = ""               # G, GL or T (experiment N)


CONDITIONS = {
    "gauss_correct": {},
    "t5": {"innovation": "t5"},
    "skew": {"innovation": "skew"},
    "contaminated_normal": {"innovation": "contam"},
    "mean_bias_0.05": {"mean_bias": 0.05},
    "scale_bias_-3pct": {"scale_bias": -0.03},
    "t5_mean_scale_bias": {"innovation": "t5", "mean_bias": 0.05, "scale_bias": -0.03},
    "rho_estimated": {"working_rho": "estimated"},
    "t5_rho_estimated": {"innovation": "t5", "working_rho": "estimated"},
    "t5_cal_30pct": {"innovation": "t5", "cal_fraction": 0.3},
    "rho_ignored": {"working_rho": "zero"},
    "patient_bias_0.5": {"patient_bias_sd": 0.5},
    "patient_bias_1.0": {"patient_bias_sd": 1.0},
}
STRENGTHS = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
STRENGTH_CONDITIONS = ("gauss_correct", "t5", "rho_ignored", "patient_bias_1.0")
SIZES = ((500, 100), (1000, 200), (2000, 500))
SIZE_CONDITIONS = ("gauss_correct", "rho_ignored", "patient_bias_1.0")
PATTERNS = {"mixed_balanced": ("mixed3", 0.5), "level_positive": ("level", 0.9),
            "scale_positive": ("scale", 0.9), "both_positive": ("both", 0.9)}
FRACTIONS = (0.1, 0.2, 0.3)
REGIMES = {"G": ("gauss", SHORT), "GL": ("gauss", LONG), "T": ("t5", SHORT)}
TRAINING_SIZES = (100, 200, 400, 800, 1600)
NEURAL_FITS = 200


def cells(experiment):
    if experiment == "R":
        out = [Design(f"R_{name}", "R", **spec) for name, spec in CONDITIONS.items()]
        out.append(Design("R_gauss_all_null", "R", reps=2000, pi0=1.0, cal_fraction=0.0))
        out.append(Design("R_t5_all_null", "R", reps=2000, pi0=1.0, cal_fraction=0.0, innovation="t5"))
        return out
    if experiment == "G":
        return [Design(f"G_{name}_r{r}", "G", r=r, **CONDITIONS[name]) for name in STRENGTH_CONDITIONS for r in STRENGTHS]
    if experiment == "S":
        return [Design(f"S_{name}_m{m}_N{n_cal}", "S", m=m, N=n_cal, **CONDITIONS[name])
                for name in SIZE_CONDITIONS for m, n_cal in SIZES]
    if experiment == "K":
        out = [Design("K_clean", "K", innovation="t5", cal_fraction=0.0)]
        for pattern, (direction, positive) in PATTERNS.items():
            for fraction in FRACTIONS:
                out.append(Design(f"K_{pattern}_f{fraction}", "K", innovation="t5", cal_fraction=fraction,
                                  cal_direction=direction, cal_positive=positive))
        return out
    if experiment == "N":
        return [Design(f"N_{regime}_M{m_tr}", "N", reps=NEURAL_FITS, innovation=law, lengths=lengths,
                       working_rho="estimated", m_tr=m_tr, regime=regime)
                for regime, (law, lengths) in REGIMES.items() for m_tr in TRAINING_SIZES]
    raise ValueError(experiment)


def stream(d, rep, role):
    return core.stable_rng(STREAMS, d.cell_id, rep, role)


def _pair(v, w):
    """The pair of level and scale scores from whitened residuals and the whitened level direction."""
    a, c, _ = sb.exact_pairs(v, w)
    return np.c_[a, c]


def patient_arrays(co, ids):
    """Covariates and responses of the chosen patients of a cohort, one row per epoch."""
    xx, yy = [], []
    for g in co['groups']:
        mask = np.isin(g['idx'], ids)
        if mask.any():
            xx.append(g['X'][mask].reshape(-1, 3))
            yy.append(g['y'][mask].ravel())
    return np.concatenate(xx), np.concatenate(yy)


def base_cell(d, **changes):
    """The first-round description of a design, which the generators read."""
    return sb.Cell(d.cell_id, d.experiment, m=d.m, n_cal=d.N, lengths=d.lengths, rho=d.rho,
                    working_rho=d.working_rho, innovation=d.innovation, pi0=d.pi0, pi0_cal=1 - d.cal_fraction,
                    r=d.r, mean_bias=d.mean_bias, scale_bias=d.scale_bias, patient_bias_sd=d.patient_bias_sd,
                    m_tr=max(d.m_tr, 1), reps=d.reps, **changes)


# ---------------------------------------------------------------------------
# Cohorts and scores
# ---------------------------------------------------------------------------

def calibration_cohort(cell, d, rng):
    """Calibration cohort with the stated nonnull fraction, departure type and share of positive signs."""
    cal = sb.cohort(replace(cell, direction=d.cal_direction), rng, d.N, 1 - d.cal_fraction)
    if d.cal_positive != 0.5:
        assert not cell.neural
        for g in cal["groups"]:
            k = g["idx"].size
            noise = (g["y"] - g["a"][:, None]) / np.exp(g["c"][:, None])
            g["a"] = np.abs(g["a"]) * np.where(rng.random(k) < d.cal_positive, 1.0, -1.0)
            g["c"] = np.abs(g["c"]) * np.where(rng.random(k) < d.cal_positive, 1.0, -1.0)
            g["y"] = g["a"][:, None] + np.exp(g["c"][:, None]) * noise
    return cal


def oracle_pair(g, d):
    """Exact pair of a group: true population functions, true correlation, known innovation law."""
    if g["X"] is None:
        mu, sd = 0.0, np.ones_like(g["y"])
    else:
        mu, sd = sb.g_mu(g["X"]), np.exp(sb.g_sigma(g["X"]))
    v = sb._prewhiten((g["y"] - mu) / sd, d.rho)
    return _pair(sb.known_law_scores(d.innovation, v), sb._prewhiten(1.0 / sd, d.rho))


def fit_silu(cell, m_tr, rng):
    """The two networks of a repetition of experiment N, fitted to training patients drawn from the cell.

    Two 64-unit SiLU layers per network, Adam, patient-disjoint early stopping."""
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(int(rng.integers(2**31 - 1)))
    co = sb.cohort(cell, rng, m_tr, .9)
    ids = rng.permutation(m_tr)
    nv = math.ceil(.1 * m_tr)
    val_ids, train_ids = ids[:nv], ids[nv:]
    x, y = patient_arrays(co, train_ids)
    xv, yv = patient_arrays(co, val_ids)
    center, spread = x.mean(0), x.std(0)
    x, xv, y, yv = [torch.as_tensor(a, dtype=torch.float32) for a in ((x - center) / spread, (xv - center) / spread, y, yv)]

    def fit(target, target_val):
        net = torch.nn.Sequential(torch.nn.Linear(3, 64), torch.nn.SiLU(), torch.nn.Linear(64, 64),
                                  torch.nn.SiLU(), torch.nn.Linear(64, 1))
        opt = torch.optim.Adam(net.parameters(), lr=.001, weight_decay=.0001)
        best, state, stale = math.inf, None, 0
        for epoch in range(200):
            net.train()
            for chunk in torch.randperm(len(x)).split(1024):
                opt.zero_grad(set_to_none=True)
                (net(x[chunk]).ravel() - target[chunk]).square().mean().backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                val = float((net(xv).ravel() - target_val).square().mean())
            if val < best - 1e-4 * max(1., best if math.isfinite(best) else 1.):
                best, state, stale = val, copy.deepcopy(net.state_dict()), 0
            else:
                stale += 1
            if stale >= 15:
                break
        assert state is not None
        net.load_state_dict(state)
        return net.eval(), epoch + 1

    mean, me = fit(y, yv)
    with torch.no_grad():
        z = torch.log((y - mean(x).ravel()).square() + 1e-8)
        zv = torch.log((yv - mean(xv).ravel()).square() + 1e-8)
    scale, se = fit(z, zv)
    return sb.Neural(mean, scale, center, spread), dict(mean_epochs=me, scale_epochs=se)


# ---------------------------------------------------------------------------
# Batches
# ---------------------------------------------------------------------------

def batch_path(out, experiment, cell_id, start, stop):
    return out / experiment / "batches" / f"{cell_id}_{start:04d}_{stop:04d}.csv"


def task_list(experiments, max_reps=None):
    """Batches in execution order.  Neural cells advance together, block by block."""
    tasks = []
    for experiment in experiments:
        designs, size = cells(experiment), BATCH[experiment]
        if experiment == "N":
            top = max(d.reps for d in designs)
            for start in range(0, top, size):
                for d in designs:
                    if start < d.reps:
                        tasks.append((experiment, d, start, min(start + size, d.reps)))
        else:
            for d in designs:
                for start in range(0, d.reps, size):
                    tasks.append((experiment, d, start, min(start + size, d.reps)))
    if max_reps is not None:
        tasks = [t for t in tasks if t[3] <= max_reps]
    return tasks
