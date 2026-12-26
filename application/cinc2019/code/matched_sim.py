"""Matched simulation for the CinC 2019 rotation design (series of different lengths; known truth).

Each replicate copies one of the 105 rotations of the application: its numbers of screened and calibration patients
and its working correlation (the estimate of the second stage) as the true AR(1) coefficient.  Series lengths are drawn from the
22,086 CinC series; innovations are Gaussian or drawn from the pooled patient-standardised whitened residuals of the
CinC calibration patients; the law of typical patients (tau_a, tau_c, r) is the one matched to the CinC data
(match_law.py).  Population mean and SD are known (0 and 1).

Analyses, as in apply_second_stage.py: first stage (fs, q), score-scale reference (ts0, q), two-stage procedure
(stage2, 0.9 q; stage2_q at q).

    python3 -I matched_sim.py --folder <matched> --tables <tables> --cells null_pool:400 null_gauss:150 out_pool_k5:150 --workers 2
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from multiprocessing import Pool
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
LENGTH_BINS = [(12, 17), (18, 23), (24, 47), (48, 10_000)]
# cell: (innovation law, key of the law of typical patients in matched_law.json, share atypical, distance in bulk SDs)
CELLS = {"null_pool": ("pool", "pool", 0.0, 0.0), "null_gauss": ("gauss", "gauss", 0.0, 0.0),
         "out_pool_k5": ("pool", "pool", 0.05, 5.0), "out_pool_k4": ("pool", "pool", 0.05, 4.0),
         "out_gauss_k5": ("gauss", "gauss", 0.05, 5.0),
         "null_pool_proc": ("pool", "pool_proc", 0.0, 0.0), "null_gauss_proc": ("gauss", "gauss_proc", 0.0, 0.0),
         "out_pool_proc_k5": ("pool", "pool_proc", 0.05, 5.0), "out_pool_proc_k4": ("pool", "pool_proc", 0.05, 4.0)}
CELL_INDEX = {name: i for i, name in enumerate(CELLS)}
S = {}


def setup(folder, tables):
    os.environ["PREDICTIVE_CACHE"] = str(Path(tables).resolve())
    sys.path.insert(0, str(HERE))
    from application import run_application as app
    from simulations import second_stage as rs
    from simulations.calibrated_slope import group_slope, joint_bh_penalties
    from simulations.simulation_base import NormalScoreCalibration, exact_pairs
    from simulations.two_stage import score_scale_pairs
    import pandas as pd
    folder = Path(folder)
    pool = np.load(folder / "pool_resp_current.npy")
    S.update(app=app, rs=rs, group_slope=group_slope, penalties=joint_bh_penalties, NS=NormalScoreCalibration,
             exact_pairs=exact_pairs, two_stage=score_scale_pairs, lengths=np.load(folder / "lengths.npy"),
             pool=(pool - pool.mean()) / pool.std(), rotations=pd.read_csv(folder / "rotations.csv"),
             law=json.loads((folder / "matched_law.json").read_text()))
    tables = np.load(folder / "rho_tables.npz")                  # deterministic per length; precomputed by rho_tables.py
    rs.s1._RHO_TABLES.update({int(n): tables[n] for n in tables.files})


def cohort(rng, size, phi, law, key, atypical, k):
    p = S["law"][key]
    n = rng.choice(S["lengths"], size)
    z1, z2 = rng.normal(size=size), rng.normal(size=size)
    c = p["tau_c"] * z1
    a = p["tau_a"] * (p["r"] * z1 + np.sqrt(1 - p["r"] ** 2) * z2)
    kind = np.zeros(size, int)
    if atypical > 0:
        out = rng.choice(size, size=int(round(atypical * size)), replace=False)
        half = out.size // 2
        a[out[:half]] = rng.choice([-1.0, 1.0], half) * k * p["tau_a"]
        kind[out[:half]] = 1
        c[out[half:]] = rng.choice([-1.0, 1.0], out.size - half) * k * p["tau_c"]
        kind[out[half:]] = 2
    patients = []
    for i in range(size):
        L = int(n[i])
        eta = rng.normal(size=L) if law == "gauss" else rng.choice(S["pool"], size=L)
        e = np.empty(L)
        e[0] = eta[0]
        for t in range(1, L):
            e[t] = phi * e[t - 1] + np.sqrt(1 - phi * phi) * eta[t]
        patients.append({"patient_id": i, "y": a[i] + np.exp(c[i]) * e, "mu": np.zeros(L), "sd": np.ones(L)})
    return patients, kind, n


def parts(patients, rho):
    app = S["app"]
    white = [app._whiten(p, rho) for p in patients]
    lengths = np.array([v.size for v, _ in white])
    out = []
    for L in np.unique(lengths):
        idx = np.flatnonzero(lengths == L)
        out.append(({"idx": idx, "n": int(L)}, np.vstack([white[i][0] for i in idx]), np.vstack([white[i][1] for i in idx])))
    return out


def replicate(task):
    cell, rep = task
    law, key, atypical, k = CELLS[cell]
    rot = S["rotations"].iloc[rep % len(S["rotations"])]
    m, N, phi = int(rot.m_test), int(rot.n_calibration), float(rot.rho_stage2)
    rng = np.random.default_rng([20261207, CELL_INDEX[cell], rep])
    test, kind, n_test = cohort(rng, m, phi, law, key, atypical, k)
    cal, _, _ = cohort(rng, N, phi, law, key, atypical, k)
    app, rs = S["app"], S["rs"]
    rho = app._rho_from_calibration(cal)
    ns = S["NS"]([app._whiten(p, rho)[0][None, :] for p in cal])

    def first(p):
        v, w1 = app._whiten(p, rho)
        na, nc, _ = S["exact_pairs"](ns.transform(v)[None, :], w1[None, :])
        return na[0], nc[0]
    fs_c, fs_t = np.array([first(p) for p in cal]), np.array([first(p) for p in test])
    ts0, _ = S["two_stage"](fs_c, fs_t)
    rho2 = rs.s1.rho_from_calibration(cal)
    stage2, _, diag = rs.second_stage_pairs(parts(cal, rho2), parts(test, rho2))
    lam, lam_w = S["penalties"](m, 0.05), S["penalties"](m, 0.9 * 0.05)
    select = lambda pairs, lam: np.linalg.norm(S["group_slope"](pairs, lam), axis=1) > 0
    sel = {"fs": select(fs_t, lam), "ts0": select(ts0, lam), "stage2": select(stage2, lam_w), "stage2_q": select(stage2, lam)}
    row = {"cell": cell, "rep": rep, "m": m, "N": N, "phi": phi, "rho_stage1": float(rho), "rho_stage2": float(rho2),
           "stage2_tau_a": diag.get("stage2_tau_a", np.nan), "stage2_tau_c": diag.get("stage2_tau_c", np.nan), "stage2_r": diag.get("stage2_r", np.nan),
           "atypical": int((kind > 0).sum())}
    for name, s in sel.items():
        false = s & (kind == 0)
        row[f"{name}_R"], row[f"{name}_V"] = int(s.sum()), int(false.sum())
        row[f"{name}_fdp"] = float(false.sum() / max(s.sum(), 1))
        row[f"{name}_level_found"] = int((s & (kind == 1)).sum())
        row[f"{name}_vol_found"] = int((s & (kind == 2)).sum())
        for lo, hi in LENGTH_BINS:
            row[f"{name}_V_len{lo}"] = int((false & (n_test >= lo) & (n_test <= hi)).sum())
    row["level_atypical"], row["vol_atypical"] = int((kind == 1).sum()), int((kind == 2).sum())
    for lo, hi in LENGTH_BINS:
        row[f"screened_len{lo}"] = int(((n_test >= lo) & (n_test <= hi)).sum())
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", required=True)
    ap.add_argument("--tables", required=True)
    ap.add_argument("--cells", nargs="+", required=True, help="cell:replicates")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    out = Path(a.folder) / "replicates.csv"
    done = set()
    if out.exists():
        with open(out) as f:
            done = {(r["cell"], int(r["rep"])) for r in csv.DictReader(f)}
    tasks = []
    for spec in a.cells:
        cell, reps = spec.split(":")
        tasks += [(cell, r) for r in range(int(reps)) if (cell, r) not in done]
    # interleave the cells so that every cell advances together
    tasks.sort(key=lambda t: (t[1], CELL_INDEX[t[0]]))
    print(f"{len(tasks)} replicates to run ({len(done)} done)", flush=True)
    with Pool(a.workers, initializer=setup, initargs=(a.folder, a.tables)) as pool:
        writer, handle = None, open(out, "a", newline="")
        for i, row in enumerate(pool.imap_unordered(replicate, tasks, chunksize=1)):
            if writer is None:
                writer = csv.DictWriter(handle, fieldnames=list(row))
                if not done:
                    writer.writeheader()
            writer.writerow(row)
            handle.flush()
            if (i + 1) % 20 == 0:
                print(f"{i + 1} of {len(tasks)}", flush=True)
        handle.close()


if __name__ == "__main__":
    main()
