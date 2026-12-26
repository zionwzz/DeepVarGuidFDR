"""Experiment on the reported signatures (Supplementary Section S6): estimation error and repeatability.

A repetition has 783 training, 168 calibration and 168 screened patients with series of 24 epochs, nonlinear
population functions learned by two SiLU networks, signals of strength r = 1 in 10% of the patients of each cohort,
and Gaussian or t5 innovations.  The signatures that group SLOPE reports on the first-stage pairs (NS-GS) are compared
with the raw effects of the patients that the BH procedure selects (NS-BH): loss against the true offsets, and change
and overlap when the innovations of the screened patients and the calibration cohort are drawn again.  The design is
set out in the file complete_tables.pdf of the repository.

    python -m simulations.signature_experiment --output simulations/results/signature_experiment

writes batches/<cell>_<start>_<stop>.csv (one row per repetition, baseline, procedure and nominal level), summary.csv,
paired_differences.csv, manifest.json and completion.json.
"""
from __future__ import annotations
import argparse
import copy
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, asdict, replace
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import time
import numpy as np
from scipy import stats
from simulations import core
from simulations import simulation_base as sb
from simulations.calibrated_slope import group_slope, joint_bh_penalties

QS = (0.05, 0.10)
STREAMS = core.SeedWords((628000521, 3766639704, 2626828863, 1905932316))
BATCH = 10

@dataclass(frozen=True)
class Design:
    cell_id: str
    reps: int = 300
    m: int = 168
    n: int = 24
    N: int = 168
    n_cal: int = 24
    m_tr: int = 783
    n_tr: int = 24
    innovation: str = "gauss"
    rho: float = 0.3
    pi0: float = 0.9
    pi0_cal: float = 0.9
    cal_mode: str = "mixed_balanced"
    r: float = 1.0
    nonlinear: bool = True

def designs():
    return [Design(f"A_silu64_{law}", innovation=law) for law in ("gauss", "t5")]

def rng_for(d, rep, role):
    return core.stable_rng(STREAMS, d.cell_id, rep, role)

def draw_cohort(d, rng, size, n, pi0, mode="mixed_balanced", effect_n=None):
    """Separate calibration lengths/sign distributions from screening effects."""
    truth = rng.random(size) >= pi0
    direction = mode.split("_")[0]
    typ = (rng.integers(0, 3, size) if direction == "mixed"
           else np.full(size, {"level": 0, "scale": 1, "both": 2}[direction]))
    X = sb._covariates(rng, size, n) if d.nonlinear else None
    mu = sb.g_mu(X) if X is not None else np.zeros((size, n))
    logsd = sb.g_sigma(X) if X is not None else np.zeros((size, n))
    information = sb._level_information(np.exp(logsd), d.rho)
    effect_n = n if effect_n is None else effect_n
    assert not d.nonlinear or effect_n == n
    effect_information = (information if effect_n == n else
                          (effect_n*(1-d.rho)+2*d.rho)/(1+d.rho))
    ra = np.where(typ == 0, d.r, np.where(typ == 2, d.r/2, 0))
    rc = np.where(typ == 1, d.r, np.where(typ == 2, d.r/2, 0))
    positive_prob = 0.9 if mode.endswith("_positive") else 0.5
    a = truth * np.where(rng.random(size) < positive_prob, 1, -1) * np.sqrt(2*ra*math.log(d.m)/effect_information)
    c = truth * np.where(rng.random(size) < positive_prob, 1, -1) * np.sqrt(rc*math.log(d.m)/(effect_n-1))
    e = sb._ar1(sb._innovations(rng, d.innovation, (size, n)), d.rho)
    return dict(X=X, mu=mu, logsd=logsd, a=a, c=c, truth=truth, typ=typ,
                information=information, y=mu+a[:, None]+np.exp(logsd+c[:, None])*e)

def repeat_measurements(d, cohort, rng):
    """Same effects and covariates; independent outcome innovations."""
    result = dict(cohort)
    e = sb._ar1(sb._innovations(rng, d.innovation, cohort["y"].shape), d.rho)
    result["y"] = cohort["mu"]+cohort["a"][:, None]+np.exp(cohort["logsd"]+cohort["c"][:, None])*e
    return result

class Oracle:
    def predict(self, cohort):
        return cohort["mu"], np.exp(cohort["logsd"])

def fit_silu(d, rng):
    """Two 64-unit SiLU layers per network; patient-disjoint early stopping."""
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(int(rng.integers(2**31-1)))
    tr = draw_cohort(d, rng, d.m_tr, d.n_tr, d.pi0)
    order = rng.permutation(d.m_tr)
    val_ids = order[:max(1, math.ceil(0.1*d.m_tr))]
    train_ids = order[len(val_ids):]
    Xtr = tr["X"][train_ids].reshape(-1, 3)
    Xval = tr["X"][val_ids].reshape(-1, 3)
    center, spread = Xtr.mean(0), Xtr.std(0)
    tensors = [torch.as_tensor(x, dtype=torch.float32) for x in (
        (Xtr-center)/spread, (Xval-center)/spread,
        tr["y"][train_ids].ravel(), tr["y"][val_ids].ravel())]
    x, xv, y, yv = tensors
    def fit(target, target_val):
        net = torch.nn.Sequential(torch.nn.Linear(3, 64), torch.nn.SiLU(),
                                  torch.nn.Linear(64, 64), torch.nn.SiLU(),
                                  torch.nn.Linear(64, 1))
        opt = torch.optim.Adam(net.parameters(), lr=0.001, weight_decay=0.0001)
        best, state, stale, epoch = math.inf, None, 0, 0
        for epoch in range(200):
            net.train()
            ids = torch.randperm(len(x))
            for chunk in ids.split(1024):
                opt.zero_grad(set_to_none=True)
                loss = (net(x[chunk]).ravel()-target[chunk]).square().mean()
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                val = float((net(xv).ravel()-target_val).square().mean())
            if val < best-1e-4*max(1., best if math.isfinite(best) else 1.):
                best, state, stale = val, copy.deepcopy(net.state_dict()), 0
            else:
                stale += 1
            if stale >= 15:
                break
        assert state is not None
        net.load_state_dict(state)
        return net.eval(), epoch+1, best
    mean, mean_epochs, mean_val = fit(y, yv)
    with torch.no_grad():
        z = torch.log((y-mean(x).ravel()).square()+1e-8)
        zv = torch.log((yv-mean(xv).ravel()).square()+1e-8)
    scale, scale_epochs, scale_val = fit(z, zv)
    meta = dict(mean_epochs=mean_epochs, scale_epochs=scale_epochs,
                mean_validation_loss=mean_val, scale_validation_loss=scale_val,
                n_train_patients=len(train_ids), n_validation_patients=len(val_ids))
    return sb.Neural(mean, scale, center, spread), meta

def fitted_scores(d, cal, scr, fitted):
    """The application pipeline, including calibration-only rho estimation."""
    cm, cs = fitted.predict(cal)
    sm, ss = fitted.predict(scr)
    resid = (cal["y"]-cm)/cs
    centered = resid-resid.mean(1, keepdims=True)
    ac = np.median((centered[:, 1:]*centered[:, :-1]).sum(1)/(centered**2).sum(1))
    rho = float(np.clip(ac+(1+4*ac)/cal["y"].shape[1], -.95, .95))
    vc = sb._prewhiten(resid, rho)
    vs = sb._prewhiten((scr["y"]-sm)/ss, rho)
    w = sb._prewhiten(1/ss, rho)
    ns = sb.NormalScoreCalibration([vc])
    za, zc, _ = sb.exact_pairs(vs, w)
    na, nc, _ = sb.exact_pairs(ns.transform(vs), w)
    information = (w*w).sum(1)
    ahat = (w*vs).sum(1)/information
    Q = np.maximum((vs*vs).sum(1)-ahat**2*information, np.finfo(float).tiny)
    chat = .5*np.log(Q/stats.chi2.ppf(.5, scr["y"].shape[1]-1))
    raw = np.c_[ahat, chat]
    assert np.isfinite(raw).all()
    return {"analytic": np.c_[za, zc], "NS": np.c_[na, nc], "raw": raw,
            "rho": rho, "cal_location": ns.beta, "cal_scale": ns.sigma,
            "baseline_mean_mse": float(np.mean((sm-scr["mu"])**2)),
            "baseline_logsd_mse": float(np.mean((np.log(ss)-scr["logsd"])**2))}

def fitted_signature(scores, q, method):
    pair = scores["NS"] if method.startswith("NS") else scores["analytic"]
    if method.endswith("GS"):
        b = group_slope(pair, joint_bh_penalties(len(pair), q))
        radius = np.linalg.norm(pair, axis=1)
        factor = np.divide(np.linalg.norm(b, axis=1), radius,
                           out=np.zeros(len(pair)), where=radius > 0)
    else:
        factor = core.adjust(np.exp(-.5*(pair*pair).sum(1)), q, "BH").astype(float)
    return factor > 0, scores["raw"]*factor[:, None]

def signature_metrics(estimate, scr):
    truth = np.c_[scr["a"], scr["c"]]
    error = (estimate-truth)**2
    weights = np.c_[scr["information"], np.full(len(truth), 2*(scr["y"].shape[1]-1))]
    out = {"a_mse": float(error[:, 0].mean()), "c_mse": float(error[:, 1].mean()),
           "joint_mse": float((weights*error).sum(1).mean())}
    for name, mask in (("nonnull", scr["truth"]), ("null", ~scr["truth"])):
        out["joint_mse_"+name] = float((weights[mask]*error[mask]).sum(1).mean()) if mask.any() else math.nan
    return out

def stability_metrics(sel, estimate, sel2, estimate2, scr):
    union = np.count_nonzero(sel | sel2)
    weights = np.c_[scr["information"], np.full(len(sel), 2*(scr["y"].shape[1]-1))]
    return {"jaccard": np.count_nonzero(sel & sel2)/union if union else math.nan,
            "both_empty": int(union == 0),
            "signature_variation": float((weights*(estimate-estimate2)**2).sum(1).mean())}

def trajectory_replicate(d, rep):
    scr = draw_cohort(d, rng_for(d, rep, "screen"), d.m, d.n, d.pi0)
    cal = draw_cohort(d, rng_for(d, rep, "calibration"), d.N, d.n_cal, d.pi0_cal, d.cal_mode, effect_n=d.n)
    fits = {"known": Oracle()}
    fits["learned"], meta = fit_silu(d, rng_for(d, rep, "training"))
    scr2 = repeat_measurements(d, scr, rng_for(d, rep, "screen_repeat"))
    cal2 = draw_cohort(d, rng_for(d, rep, "calibration_repeat"),
                       d.N, d.n_cal, d.pi0_cal, d.cal_mode, effect_n=d.n)
    rows = []
    for baseline, fit in fits.items():
        scores = fitted_scores(d, cal, scr, fit)
        scores2 = fitted_scores(d, cal2, scr2, fit)
        for q in QS:
            for method in ("analytic-GS", "analytic-BH", "NS-GS", "NS-BH"):
                sel, estimate = fitted_signature(scores, q, method)
                result = core.metrics(sel, scr["truth"])
                if method.startswith("NS"):
                    result.update(signature_metrics(estimate, scr))
                    result["raw_joint_mse"] = signature_metrics(scores["raw"], scr)["joint_mse"]
                    result["zero_joint_mse"] = signature_metrics(np.zeros_like(estimate), scr)["joint_mse"]
                    sel2, estimate2 = fitted_signature(scores2, q, method)
                    result.update(stability_metrics(sel, estimate, sel2, estimate2, scr))
                rows.append(dict(cell=d.cell_id, rep=rep,
                                 baseline=baseline, method=method, q=q, **result,
                                 rho_w=scores["rho"], cal_location=scores["cal_location"],
                                 cal_scale=scores["cal_scale"],
                                 baseline_mean_mse=scores["baseline_mean_mse"],
                                 baseline_logsd_mse=scores["baseline_logsd_mse"], **meta))
    return rows

def run_batch(task):
    d, start, stop = task
    tic = time.perf_counter()
    rows = []
    for rep in range(start, stop):
        rows.extend(trajectory_replicate(d, rep))
    return d.cell_id, start, stop, rows, time.perf_counter()-tic

def summarise(out, cells):
    import pandas as pd
    records = pd.concat([pd.read_csv(p) for p in sorted((out/"batches").glob("*.csv"))], ignore_index=True)
    assert not records.duplicated(["cell", "rep", "baseline", "method", "q"]).any()
    summary = core.summarise_rows(records.to_dict("records"), ("cell", "baseline", "method", "q"))
    by_id = {d.cell_id: asdict(d) for d in cells}
    for r in summary:
        r.update({k: v for k, v in by_id[r["cell"]].items() if k != "cell_id"})
        assert r["n_replicates"] == r["reps"], r
    core.write_csv(out/"summary.csv", summary)
    keys = ["cell", "baseline", "q", "rep"]
    metric_names = ["FDP", "power", "joint_mse", "joint_mse_nonnull", "joint_mse_null",
                    "a_mse", "c_mse", "jaccard", "signature_variation", "R"]
    differences = []
    for prefix in ("NS", "analytic"):
        gs = records[records.method == prefix+"-GS"].set_index(keys)
        bh = records[records.method == prefix+"-BH"].set_index(keys)
        if gs.empty:
            continue
        for name in metric_names:
            if name in records:
                value = gs[name]-bh[name]
                for key, x in value.items():
                    differences.append(dict(zip(keys, key), metric=name, calibration=prefix, difference=x))
    paired = core.summarise_rows(differences, ("cell", "baseline", "q", "calibration", "metric"))
    core.write_csv(out/"paired_differences.csv", paired)
    core.write_json(out/"completion.json", {"complete": True, "cells": len(cells),
                    "replications": sum(d.reps for d in cells), "rows": len(records)})

def manifest(cells, smoke=False):
    return dict(experiment="signatures", seed_entropy=core.SEED_ENTROPY, streams=list(STREAMS), qs=list(QS),
                cells=[asdict(d) for d in cells], smoke=smoke, python=platform.python_version(),
                packages={p: importlib.metadata.version(p) for p in ("numpy", "scipy", "pandas", "torch")})

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--output", default="simulations/results/signature_experiment")
    ap.add_argument("--smoke", action="store_true", help="two repetitions of the first cell")
    args = ap.parse_args()
    cells = designs()
    if args.smoke:
        cells = [replace(cells[0], reps=2)]
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    record, mp = manifest(cells, args.smoke), out/"manifest.json"
    if mp.exists():
        assert json.loads(mp.read_text()) == json.loads(json.dumps(record)), "The manifest of this folder is of another run."
    else:
        core.write_json(mp, record)
    tasks = []
    for d in cells:
        for start in range(0, d.reps, BATCH):
            stop = min(d.reps, start+BATCH)
            if not (out/"batches"/f"{d.cell_id}_{start:04d}_{stop:04d}.csv").exists():
                tasks.append((d, start, stop))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_batch, t) for t in tasks]
        for i, f in enumerate(as_completed(futures), 1):
            cid, start, stop, rows, elapsed = f.result()
            path = out/"batches"/f"{cid}_{start:04d}_{stop:04d}.csv"
            core.write_csv(path.with_suffix(".partial"), rows)
            path.with_suffix(".partial").replace(path)
            print(f"{cid} reps {start}-{stop}: {elapsed:.1f}s ({i}/{len(tasks)} batches)", flush=True)
    summarise(out, cells)
    print("Complete:", sum(d.reps for d in cells), "replications", flush=True)

if __name__ == "__main__":
    main()
