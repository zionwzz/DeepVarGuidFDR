"""The main simulation study: runner of its six experiments (Section 4 of the paper, Supplementary Section S5).

Designs, cohorts and random streams of experiments R, G, S, K and N are those of ``main_designs``; experiment H is
defined here.  Arms written for every repetition:

  analytic  Gaussian pair, no calibration
  NS        first stage only
  oracle    benchmark: true population functions, true correlation, known innovation law
  TS        two-stage calibration: first stage with the calibration constants of ``stage1_reference``, second stage,
            group SLOPE and BH at the working level 0.9 q
  PL        second stage applied to the analytic pair, working level 0.9 q   (experiments R and N)
  TSq, TS8  the two-stage pairs at the level q itself (no margin) and at 0.8 q
  NS2       first stage with the calibration constants of ``stage1_reference``, no second stage
  TS0, PL0  the score-scale reference (``two_stage.score_scale_pairs``) on the first-stage and on the analytic pair

Experiment H: typical patients differ.  Every patient has a level effect (in within-patient SDs) and a log-SD
effect drawn from a Gaussian law, the same for calibration and screening patients; 5% of both cohorts are atypical,
half with a level effect and half with a log-SD effect at k bulk SDs from the centre (all in log SD when the bulk has
no level spread).  m = 1000, N = 200, series of 100 to 400 epochs, AR(1) 0.3 known, Gaussian or t5 innovations.
  five bulks (SD of level, SD of log SD, correlation): weak 0.30, 0.10; moderate 0.75, 0.25; strong 1.25, 0.40;
      volatility only 0, 0.40; correlated 1.25, 0.40, -0.4; atypical patients at k = 5                  (200 repetitions)
  distance: moderate bulk, k = 3, 3.5, 4, 4.5, 6                                                         (200 repetitions)
  nobody atypical: moderate bulk (the mean false discovery proportion is the probability of any selection)  (1000)
  series as in the application: 144 epochs for everybody, AR(1) 0.83, t5, bulk 2.9 and 0.42;
      nobody atypical (1000), atypical patients at k = 4 and k = 6 (200)
Arms analytic, NS, NS2, TS0, TS, TSq, TS8.  Columns power_level and power_volatility give the power by kind.

Where the working correlation is estimated (two rows of R, experiment N) the arms TS, TSq, TS8, PL and NS2 use the
median-unbiased estimate of ``stage1_reference.rho_from_calibration``; the other arms use the median lag-one
autocorrelation with its first-order correction.
The columns ref_mu_a, ref_s_a, ... describe the reference routine applied to the linear scores of the second stage
(level and log SD in units in which the sampling noise is about one); the columns score_ref_* describe it applied to
the first-stage pairs, as the score-scale reference does.  Columns stage2_* are diagnostics of the second stage.

    bash run_main_study.sh start [workers]     tables of the reference law, manifests, then the workers (all experiments)
    bash run_main_study.sh status              batches and repetitions done
    bash run_main_study.sh finalise            summaries of what is done so far (also written every half hour while workers run)

or by hand
    python -m simulations.main_study --warm                                   (once, before the workers)
    python -m simulations.main_study --prepare
    python -m simulations.main_study --experiments R H G K S N               (any number of processes)
    python -m simulations.main_study_finalise

Several processes may run at once; batches are claimed with lock files.  A batch in which a repetition raises an
error is not written: the error is kept in <batch>.error.txt, the worker continues, and the cell is reported as
incomplete by ``main_study_finalise`` and ``main_study_progress``.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import signal
import sys
import time
import traceback

import numpy as np

from simulations import core, simulation_base as sb, main_designs as md, two_stage
from simulations import second_stage as rs
from simulations.main_designs import _pair

ROOT = Path(__file__).resolve().parents[1]
QS = md.QS
EXPERIMENTS = md.EXPERIMENTS + ("H",)
BATCH = {**md.BATCH, "H": 25}
WORKING = {"TS": rs.WORKING, "PL": rs.WORKING, "TS8": 0.8}
batch_path = md.batch_path
BULKS = {"weak": (0.30, 0.10, 0.0), "moderate": (0.75, 0.25, 0.0), "strong": (1.25, 0.40, 0.0),
         "volatility": (0.0, 0.40, 0.0), "correlated": (1.25, 0.40, -0.4)}


@dataclass(frozen=True)
class HDesign:
    cell_id: str
    experiment: str = "H"
    reps: int = 200
    m: int = 1000                  # screening patients
    N: int = 200                   # calibration patients
    lengths: tuple = md.LENGTHS
    rho: float = 0.3               # AR(1) coefficient, known
    innovation: str = "gauss"
    tau_a: float = 0.0             # SD of the level effects of typical patients, in within-patient SDs
    tau_c: float = 0.0             # SD of their log-SD effects
    corr: float = 0.0              # correlation of the two effects
    atypical: float = 0.05         # share of atypical patients, screening and calibration cohorts alike
    k: float = 5.0                 # distance of an atypical patient from the centre, in bulk SDs of its coordinate


def h_cells():
    out = []
    for law in ("gauss", "t5"):
        for name, (tau_a, tau_c, corr) in BULKS.items():
            out.append(HDesign(f"H_{law}_{name}_k5.0", innovation=law, tau_a=tau_a, tau_c=tau_c, corr=corr))
        tau_a, tau_c, corr = BULKS["moderate"]
        for k in (3.0, 3.5, 4.0, 4.5, 6.0):
            out.append(HDesign(f"H_{law}_moderate_k{k}", innovation=law, tau_a=tau_a, tau_c=tau_c, corr=corr, k=k))
        out.append(HDesign(f"H_{law}_moderate_nobody_atypical", reps=1000, innovation=law, tau_a=tau_a, tau_c=tau_c, corr=corr, atypical=0.0))
    app = dict(lengths=(144,), rho=0.83, innovation="t5", tau_a=2.9, tau_c=0.42)
    out.append(HDesign("H_app_nobody_atypical", reps=1000, atypical=0.0, **app))
    out += [HDesign(f"H_app_k{k}", k=k, **app) for k in (4.0, 6.0)]
    return out


def cells(experiment):
    return h_cells() if experiment == "H" else md.cells(experiment)


def task_list(experiments, max_reps=None, batch=None):
    tasks = []
    for experiment in experiments:
        if experiment != "H" and batch is None:
            tasks += md.task_list([experiment], max_reps)
            continue
        size = batch or BATCH[experiment]
        for d in cells(experiment):
            for start in range(0, d.reps, size):
                if max_reps is None or min(start + size, d.reps) <= max_reps:
                    tasks.append((experiment, d, start, min(start + size, d.reps)))
    return tasks


def _patients(groups, predictions):
    """Calibration patients as the list of series that ``stage1_reference.rho_from_calibration`` reads."""
    out = []
    for g, (mu, sd) in zip(groups, predictions):
        mu, sd = np.broadcast_to(mu, g["y"].shape), np.broadcast_to(sd, g["y"].shape)
        out += [{"y": g["y"][i], "mu": mu[i], "sd": sd[i]} for i in range(g["y"].shape[0])]
    return out


def _parts(groups, predictions, rho):
    return [(g, sb._prewhiten((g["y"] - mu) / sd, rho), sb._prewhiten(1.0 / sd, rho)) for g, (mu, sd) in zip(groups, predictions)]


def add_second_stages(arms, cal_out, cal_parts, scr_parts, stage2_parts, want_pl):
    """The arms of the score-scale reference and of the two-stage procedure; returns the diagnostics of a repetition."""
    arms["TS0"], reference = two_stage.score_scale_pairs(cal_out["NS"], arms["NS"], cal_out["cluster"])
    diag = {"score_" + k: v for k, v in reference.summary().items()}
    arms["TS"], arms["NS2"], stage2_diag = rs.second_stage_pairs(*stage2_parts)
    arms["TSq"] = arms["TS8"] = arms["TS"]
    diag.update(stage2_diag)
    if want_pl:
        arms["PL0"], _ = two_stage.score_scale_pairs(cal_out["analytic"], arms["analytic"], cal_out["cluster"])
        arms["PL"], _, _ = rs.second_stage_pairs(cal_parts, scr_parts, analytic=True)
    return diag


def known_replicate(d, rep):
    """One repetition with specified population functions (experiments R, G, S and K); data as main_designs.known_replicate."""
    cell = md.base_cell(d)
    rng = md.stream(d, rep, "data")
    scr = sb.cohort(cell, rng, d.m, d.pi0)
    cal = md.calibration_cohort(cell, d, rng)
    if d.patient_bias_sd > 0:
        sb._patient_bias(scr, rng, d.patient_bias_sd)
        sb._patient_bias(cal, rng, d.patient_bias_sd)
    nuis = sb.Nuisance(cell, None)
    rho_w = nuis.rho_w if nuis.rho_w is not None else sb.estimate_rho(cal, nuis)
    cal_parts = sb.whitened_residuals(cal, nuis, rho_w)
    scr_parts = sb.whitened_residuals(scr, nuis, rho_w)
    ns = sb.NormalScoreCalibration([v for _, v, _ in cal_parts])
    cal_out = {"analytic": np.empty((d.N, 2)), "NS": np.empty((d.N, 2)), "cluster": np.arange(d.N)}
    for g, v, w in cal_parts:
        cal_out["analytic"][g["idx"]] = _pair(v, w)
        cal_out["NS"][g["idx"]] = _pair(ns.transform(v), w)
    arms = {name: np.empty((d.m, 2)) for name in ("analytic", "NS", "oracle")}
    for g, v, w in scr_parts:
        arms["analytic"][g["idx"]] = _pair(v, w)
        arms["NS"][g["idx"]] = _pair(ns.transform(v), w)
        arms["oracle"][g["idx"]] = md.oracle_pair(g, d)
    rho_r, stage2_parts = rho_w, (cal_parts, scr_parts)
    if nuis.rho_w is None:                              # estimated: the two-stage procedure has its own estimate
        cal_pred = [nuis.mean_sd(g) for g in cal["groups"]]
        rho_r = rs.s1.rho_from_calibration(_patients(cal["groups"], cal_pred))
        stage2_parts = (_parts(cal["groups"], cal_pred, rho_r), _parts(scr["groups"], [nuis.mean_sd(g) for g in scr["groups"]], rho_r))
    diag = add_second_stages(arms, cal_out, cal_parts, scr_parts, stage2_parts, want_pl=d.experiment == "R")
    common = {"cell": d.cell_id, "experiment": d.experiment, "rep": rep, "baseline": "specified",
              "rho_w": rho_w, "rho_stage2": rho_r, **diag}
    return rs.score_arms(arms, scr["nonnull"], common, QS, WORKING)


def neural_replicate(d, rep):
    """One repetition with learned population functions (experiment N); fits and data as main_designs.neural_replicate."""
    cell = md.base_cell(d, neural=True)
    fit, meta = md.fit_silu(cell, d.m_tr, md.stream(d, rep, "training"))
    cal = sb.cohort(cell, md.stream(d, rep, "calibration"), d.N, 1 - d.cal_fraction)
    scr = sb.cohort(cell, md.stream(d, rep, "screening"), d.m, d.pi0)
    cal_pred = [fit.predict(g) for g in cal["groups"]]
    scr_pred = [fit.predict(g) for g in scr["groups"]]
    ac = []
    for g, (mu, sd) in zip(cal["groups"], cal_pred):
        r = (g["y"] - mu) / sd
        r = r - r.mean(1, keepdims=True)
        ac.append((r[:, 1:] * r[:, :-1]).sum(1) / (r * r).sum(1))
    ac = float(np.median(np.concatenate(ac)))
    nbar = float(np.mean([g["n"] for g in cal["groups"]]))
    rho = float(np.clip(ac + (1 + 4 * ac) / nbar, -.95, .95))
    cal_parts, scr_parts = _parts(cal["groups"], cal_pred, rho), _parts(scr["groups"], scr_pred, rho)
    ns = sb.NormalScoreCalibration([v for _, v, _ in cal_parts])
    cal_out = {"analytic": np.empty((d.N, 2)), "NS": np.empty((d.N, 2)), "cluster": np.arange(d.N)}
    for g, v, w in cal_parts:
        cal_out["analytic"][g["idx"]] = _pair(v, w)
        cal_out["NS"][g["idx"]] = _pair(ns.transform(v), w)
    arms = {name: np.empty((d.m, 2)) for name in ("analytic", "NS", "oracle")}
    errors = {"mu": [], "logsd": []}
    for (g, v, w), (mu, sd) in zip(scr_parts, scr_pred):
        arms["analytic"][g["idx"]] = _pair(v, w)
        arms["NS"][g["idx"]] = _pair(ns.transform(v), w)
        arms["oracle"][g["idx"]] = md.oracle_pair(g, d)
        for key, err in (("mu", mu - sb.g_mu(g["X"])), ("logsd", np.log(sd) - sb.g_sigma(g["X"]))):
            errors[key].extend(np.square(err).mean(1))
    rho_r = rs.s1.rho_from_calibration(_patients(cal["groups"], cal_pred))
    stage2_parts = (_parts(cal["groups"], cal_pred, rho_r), _parts(scr["groups"], scr_pred, rho_r))
    diag = add_second_stages(arms, cal_out, cal_parts, scr_parts, stage2_parts, want_pl=True)
    common = {"cell": d.cell_id, "experiment": "N", "rep": rep, "baseline": "learned", "rho_w": rho, "rho_stage2": rho_r,
              "mean_epochs": meta["mean_epochs"], "scale_epochs": meta["scale_epochs"], **diag}
    for key in errors:
        common["rmse_" + key] = float(np.sqrt(np.mean(errors[key])))
    return rs.score_arms(arms, scr["nonnull"], common, QS, WORKING)


def h_cohort(d, cell, rng, size):
    """A cohort of experiment H: every patient has effects from the bulk law; atypical patients lie far outside it."""
    co = sb.cohort(cell, rng, size, 1.0)                       # nobody nonnull: y is the unit-variance AR(1) series
    z1, z2 = rng.normal(size=size), rng.normal(size=size)
    c = d.tau_c * z1
    a = d.tau_a * (d.corr * z1 + math.sqrt(1 - d.corr**2) * z2)
    kind = np.zeros(size, int)                                  # 0 typical, 1 atypical level, 2 atypical log SD
    if d.atypical > 0:
        out = rng.choice(size, size=int(round(d.atypical * size)), replace=False)
        half = out.size // 2 if d.tau_a > 0 else 0              # no level spread in the bulk: all atypical in log SD
        a[out[:half]] = rng.choice([-1.0, 1.0], half) * d.k * d.tau_a
        kind[out[:half]] = 1
        c[out[half:]] = rng.choice([-1.0, 1.0], out.size - half) * d.k * d.tau_c
        kind[out[half:]] = 2
    for g in co["groups"]:
        g["a"], g["c"] = a[g["idx"]], c[g["idx"]]
        g["y"] = g["a"][:, None] + np.exp(g["c"])[:, None] * g["y"]
        g["nonnull"] = kind[g["idx"]] > 0
    co["nonnull"], co["kind"] = kind > 0, kind
    return co


def h_replicate(d, rep):
    """One repetition of experiment H (specified population functions, known correlation)."""
    cell = md.base_cell(md.Design(d.cell_id, "H", reps=d.reps, m=d.m, N=d.N, lengths=d.lengths, rho=d.rho,
                                  innovation=d.innovation, pi0=1.0, cal_fraction=0.0))
    rng = md.stream(d, rep, "data")
    scr = h_cohort(d, cell, rng, d.m)
    cal = h_cohort(d, cell, rng, d.N)
    nuis = sb.Nuisance(cell, None)
    cal_parts = sb.whitened_residuals(cal, nuis, d.rho)
    scr_parts = sb.whitened_residuals(scr, nuis, d.rho)
    ns = sb.NormalScoreCalibration([v for _, v, _ in cal_parts])
    cal_out = {"analytic": np.empty((d.N, 2)), "NS": np.empty((d.N, 2)), "cluster": np.arange(d.N)}
    for g, v, w in cal_parts:
        cal_out["analytic"][g["idx"]] = _pair(v, w)
        cal_out["NS"][g["idx"]] = _pair(ns.transform(v), w)
    arms = {name: np.empty((d.m, 2)) for name in ("analytic", "NS")}
    for g, v, w in scr_parts:
        arms["analytic"][g["idx"]] = _pair(v, w)
        arms["NS"][g["idx"]] = _pair(ns.transform(v), w)
    diag = add_second_stages(arms, cal_out, cal_parts, scr_parts, (cal_parts, scr_parts), want_pl=False)
    common = {"cell": d.cell_id, "experiment": "H", "rep": rep, "baseline": "specified", "rho_w": d.rho, "rho_stage2": d.rho, **diag}
    level, vol = scr["kind"] == 1, scr["kind"] == 2

    def by_kind(selected):
        return {"power_level": float(selected[level].mean()) if level.any() else float("nan"),
                "power_volatility": float(selected[vol].mean()) if vol.any() else float("nan"),
                "any_false": float((selected & ~scr["nonnull"]).any())}
    return rs.score_arms(arms, scr["nonnull"], common, QS, WORKING, extra=by_kind)


def replicate(d, rep):
    if d.experiment == "H":
        return h_replicate(d, rep)
    return neural_replicate(d, rep) if d.experiment == "N" else known_replicate(d, rep)


def manifest(experiment):
    packages = {}
    for p in ("numpy", "scipy", "pandas", "torch", "scikit-learn"):
        try:
            packages[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            packages[p] = None
    return {"experiment": experiment, "seed_entropy": core.SEED_ENTROPY, "streams": list(md.STREAMS), "qs": list(QS),
            "working_level": WORKING, "cells": [asdict(d) for d in cells(experiment)],
            "python": platform.python_version(), "packages": packages}


def reference_sizes(experiments):
    return sorted({d.m + d.N for e in experiments for d in cells(e)})


def prepare(experiments, out):
    """Folders and manifests; an existing manifest must be the current one."""
    for experiment in experiments:
        folder = out / experiment
        (folder / "batches").mkdir(parents=True, exist_ok=True)
        current = json.loads(json.dumps(manifest(experiment)))
        path = folder / "manifest.json"
        if path.exists():
            assert json.loads(path.read_text()) == current, "The manifest of this folder is of another run."
        else:
            core.write_json(path, current)


def run(experiments, out, max_reps=None, only=None, batch=None):
    prepare(experiments, out)
    for experiment, d, start, stop in task_list(experiments, max_reps, batch):
        if only and d.cell_id not in only:
            continue
        target = batch_path(out, experiment, d.cell_id, start, stop)
        lock, error = target.with_suffix(".lock"), target.with_suffix(".error.txt")
        if target.exists() or error.exists():
            continue
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            continue
        try:
            tic = time.perf_counter()
            rows, rep = [], start
            for rep in range(start, stop):
                rows.extend(replicate(d, rep))
            partial = target.with_suffix(".partial")
            core.write_csv(partial, rows)
            partial.replace(target)
            print(f"{experiment} {d.cell_id} {start}-{stop}: {time.perf_counter() - tic:.1f}s", flush=True)
        except Exception:
            # the batch is left unwritten and marked, and the worker goes on; the cell then shows as incomplete
            error.write_text(f"{experiment} {d.cell_id} batch {start}-{stop}, repetition {rep}\n" + traceback.format_exc())
            print(f"{experiment} {d.cell_id} {start}-{stop}: FAILED at repetition {rep} ({error.name})", flush=True)
        finally:
            lock.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiments", nargs="*", default=list(EXPERIMENTS), choices=EXPERIMENTS)
    ap.add_argument("--output", default="simulations/results/main_study")
    ap.add_argument("--max-reps", type=int, default=None, help="only batches ending at or before this repetition")
    ap.add_argument("--cells", nargs="*", default=None, help="only these cells")
    ap.add_argument("--warm", action="store_true", help="compute the tables of the exact reference law and stop")
    ap.add_argument("--test-batch", type=int, default=None, help="batch size for a trial run; use a separate output folder")
    ap.add_argument("--clear-locks", action="store_true", help="remove the lock files of interrupted batches (no worker may be running)")
    ap.add_argument("--prepare", action="store_true", help="write the manifests and stop (before several workers are started)")
    a = ap.parse_args()
    out = Path(a.output)
    if a.warm:
        rs.warm_tables(reference_sizes(a.experiments))
        print("tables ready for reference sets of", reference_sizes(a.experiments))
        return
    if a.clear_locks:
        for lock in out.glob("*/batches/*.lock"):
            lock.unlink()
    if a.prepare:
        prepare(a.experiments, out)
        return
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))       # a stopped worker removes the lock of its batch
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass
    run(a.experiments, out, a.max_reps, set(a.cells) if a.cells else None, a.test_batch)


if __name__ == "__main__":
    main()
