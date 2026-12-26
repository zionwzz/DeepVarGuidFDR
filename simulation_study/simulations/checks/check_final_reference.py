"""Checks of the final standardisation of the second stage (Supplementary Sections S2 and S4.1).

The final standardisation refers each coordinate of a pair to a normal law fitted to the centre of the reference set
by truncated likelihood and transforms the standardised score by the reference function F_n.  Three checks:

  functions   for every tabulated F_n in the folder of tables: the largest amount by which |Phi^{-1} F_n(t)| exceeds
              |t| (zeta) and the largest score at which it does, over scores from 0 to 12 and values of the
              standardised volatility coordinate from -12 to 12
  windows     reference sets of n - 1 standard normal scores and one score beyond every window: the largest upper
              limit of the windows that the routine uses, in units of the final fit ((b - mu) / sqrt(s^2 + v_mu))
  pairs       pairs that are exactly N_2(0, I_2) for N calibration and m screening patients, every patient null:
              probability of any selection by group SLOPE at q and at 0.9 q, and tail frequencies of the final
              coordinates relative to the standard normal law
  far         the simulated reference sets behind every tabulated F_n have one member at 12 standard units; the fits
              are recomputed with that member at 30 and compared (a fit is unchanged when the member at 12 lay in
              no window of the routine), with the largest change of Phi^{-1} F_n over the grid of the first check

    python3 check_final_reference.py --package <folder with simulations/> --tables <folder of tables> --out <folder> \
        functions windows pairs far [--sizes 212:212 100:500 200:1000] [--extra-tables 304 336 2500] [--replicates 20000] [--workers 4]

Random streams: (20261207, 31, stream, index).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import special

SEED = (20261207, 31)
S = {}


def setup(package, tables):
    os.environ["PREDICTIVE_CACHE"] = str(Path(tables).resolve())
    sys.path.insert(0, str(Path(package).resolve()))
    from simulations import second_stage as rs
    from simulations import two_stage
    from simulations.calibrated_slope import group_slope, joint_bh_penalties
    S.update(rs=rs, pr=rs.pr, fit=rs.fit_reference, two_stage=two_stage, group_slope=group_slope, penalties=joint_bh_penalties)


def reference_function(tab, t, x):
    """Phi^{-1} F_n at standardised scores t >= 0 and standardised covariate x (as predictive_reference.predictive_score)."""
    mu, beta, s, v_mu, v_beta = (tab[:, k][None, :] for k in range(5))
    arg = mu + beta * x + np.asarray(t, float)[:, None] * np.sqrt(s**2 + v_mu + v_beta * x**2)
    return -special.ndtri(np.maximum(special.ndtr(-arg).mean(axis=1), np.finfo(float).tiny))


GRID_T = np.r_[np.arange(0.0, 1.0, 0.01), np.arange(1.0, 12.01, 0.05)]
GRID_X = np.arange(-12.0, 12.01, 0.25)


def check_functions(tables):
    t = GRID_T
    rows = []
    for path in sorted(Path(tables).glob("pivot_n*_r*_d*_s0.npy")):
        n_ref = int(path.name.split("_")[1][1:])
        regression = path.name.split("_")[2] == "r1"
        tab = np.load(path)
        xs = GRID_X if regression else np.array([0.0])
        excess = np.array([reference_function(tab, t, x) - t for x in xs])
        above = t[(excess > 0).any(axis=0)]
        at = {f"h({v:g})": round(float(reference_function(tab, np.array([v]), 0.0)[0]), 3) for v in (3.0, 4.0, 5.0)}
        rows.append({"n_reference": n_ref, "linear_term": regression, "fits": int(len(tab)), "zeta": max(float(excess.max()), 0.0),
                     "largest_score_with_excess": float(above.max()) if len(above) else None, **at})
    return rows


def traced_fit(z):
    """reference_fit of simulations/two_stage.py, step by step, with the windows it uses."""
    ts = S["two_stage"]
    median = float(np.median(z))
    scale0 = float(1.4826 * np.median(np.abs(z - median)))
    window = (median - ts.C_START * scale0, median + ts.C_START * scale0)
    windows = [window]
    fit = ts.truncated_normal_fit(z, window)
    updates = 0
    while not fit["skipped"] and updates < ts.MAX_UPDATES:
        window = (fit["mu"] - ts.C_WINDOW * fit["s"], fit["mu"] + ts.C_WINDOW * fit["s"])
        windows.append(window)
        new = ts.truncated_normal_fit(z, window)
        updates += 1
        if new["skipped"]:
            fit = new
            break
        stable = abs(new["mu"] - fit["mu"]) < ts.TOLERANCE * fit["s"] and abs(math.log(new["s"] / fit["s"])) < ts.TOLERANCE
        fit = new
        if stable:
            break
    return fit, windows


def windows_task(task):
    n_ref, start, stop = task
    out = []
    for b in range(start, stop):
        rng = np.random.default_rng([*SEED, 1, n_ref, b])
        z = rng.normal(size=n_ref)
        z[0] = 12.0
        fit, windows = traced_fit(z)
        ref = S["two_stage"].reference_fit(z)
        assert fit["mu"] == ref["mu"] and fit["s"] == ref["s"], "the traced fit is not the routine's fit"
        if fit["skipped"]:
            continue
        sd = math.sqrt(fit["s"] ** 2 + fit["var_mu"])
        out.append(((max(hi for _, hi in windows) - fit["mu"]) / sd, (fit["mu"] - min(lo for lo, _ in windows)) / sd, len(windows) - 1))
    return out


def far_task(task):
    n_ref, regression, draws = task
    pr = S["pr"]
    stored = pr.table(n_ref, S["fit"], regression, draws)
    pr.FAR = 30.0
    again = pr._draws(n_ref, S["fit"], regression, draws, 0)
    pr.FAR = 12.0
    same_shape = again.shape == stored.shape
    changed = int((np.abs(again - stored).max(axis=1) > 1e-12).sum()) if same_shape else -1
    shift = 0.0
    if changed != 0:
        xs = GRID_X if regression else np.array([0.0])
        shift = max(float(np.max(np.abs(reference_function(again, GRID_T, x) - reference_function(stored, GRID_T, x)))) for x in xs)
    return {"n_reference": n_ref, "linear_term": bool(regression), "fits": int(len(stored)), "changed": changed,
            "largest_change_of_function": shift}


def pairs_task(task):
    n_cal, m, start, stop = task
    lam = {"q": S["penalties"](m, 0.05), "0.9q": S["penalties"](m, 0.045)}
    out = []
    for b in range(start, stop):
        rng = np.random.default_rng([*SEED, 2, n_cal, m, b])
        cal, scr = rng.normal(size=(n_cal, 2)), rng.normal(size=(m, 2))
        final, _ = S["pr"].final_pairs_predictive(cal, scr, S["fit"])
        row = [float((np.linalg.norm(S["group_slope"](final, lam[k]), axis=1) > 0).any()) for k in ("q", "0.9q")]
        row += [float((np.linalg.norm(S["group_slope"](scr, lam["q"]), axis=1) > 0).any())]          # the reference known
        row += [float((np.abs(final[:, k]) > c).sum()) for k in (0, 1) for c in (3.0, 3.5, 4.0)]
        row += [float((np.linalg.norm(final, axis=1) > c).sum()) for c in (3.5, 4.0)]
        out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checks", nargs="+", choices=["functions", "windows", "pairs", "far"])
    ap.add_argument("--package", required=True)
    ap.add_argument("--tables", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sizes", nargs="*", default=["212:212", "100:500", "200:1000"], help="calibration:screening")
    ap.add_argument("--replicates", type=int, default=20000)
    ap.add_argument("--window-sets", type=int, default=4000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--extra-tables", nargs="*", type=int, default=[], help="further sizes of the reference set whose functions are checked")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    setup(a.package, a.tables)
    sizes = [tuple(int(v) for v in s.split(":")) for s in a.sizes]
    for n_ref in sorted({n_cal + m for n_cal, m in sizes} | set(a.extra_tables)):      # tables of the reference law, once, before the workers start
        for regression in (False, True):
            S["pr"].table(n_ref, S["fit"], regression)
    result = {}
    if "functions" in a.checks:
        result["functions"] = check_functions(a.tables)
        print(json.dumps(result["functions"], indent=1), flush=True)
    with Pool(a.workers, initializer=setup, initargs=(a.package, a.tables)) as pool:
        if "windows" in a.checks:
            result["windows"] = []
            for n_ref in sorted({n_cal + m for n_cal, m in sizes}):
                step = 100
                rows = np.array([r for part in pool.imap(windows_task, [(n_ref, k, min(k + step, a.window_sets)) for k in range(0, a.window_sets, step)]) for r in part])
                reach = np.maximum(rows[:, 0], rows[:, 1])
                result["windows"].append({"n_reference": n_ref, "sets": int(len(rows)),
                                          "reach_quantiles_50_90_99": [float(np.quantile(reach, p)) for p in (0.5, 0.9, 0.99)],
                                          "reach_max": float(reach.max()),
                                          "share_reach_above": {f"{c:g}": float((reach > c).mean()) for c in (2.5, 3.0, 3.5, 4.0)},
                                          "share_ten_updates": float((rows[:, 2] >= 10).mean())})
                print(json.dumps(result["windows"][-1]), flush=True)
        if "far" in a.checks:
            tasks = []
            for path in sorted(Path(a.tables).glob("pivot_n*_r*_d*_s0.npy")):
                bits = path.name.split("_")
                tasks.append((int(bits[1][1:]), bits[2] == "r1", int(bits[3][1:])))
            tasks.sort(key=lambda t: -t[0] * (3 if t[1] else 1))
            result["far"] = sorted(pool.imap_unordered(far_task, tasks), key=lambda r: (r["n_reference"], r["linear_term"]))
            print(json.dumps(result["far"]), flush=True)
        if "pairs" in a.checks:
            result["pairs"] = []
            for n_cal, m in sizes:
                step = 50
                rows = np.array([r for part in pool.imap(pairs_task, [(n_cal, m, k, min(k + step, a.replicates)) for k in range(0, a.replicates, step)]) for r in part])
                B = len(rows)
                se = lambda p: math.sqrt(p * (1 - p) / B)
                p_q, p_w, p_known = rows[:, 0].mean(), rows[:, 1].mean(), rows[:, 2].mean()
                expect = {c: 2 * special.ndtr(-c) * m for c in (3.0, 3.5, 4.0)}
                item = {"calibration": n_cal, "screening": m, "replicates": B,
                        "any_selection_at_q": [100 * p_q, 100 * se(p_q)], "any_selection_at_0.9q": [100 * p_w, 100 * se(p_w)],
                        "any_selection_reference_known_at_q": [100 * p_known, 100 * se(p_known)]}
                for j, (name, c) in enumerate([(k, c) for k in ("level", "volatility") for c in (3.0, 3.5, 4.0)]):
                    counts = rows[:, 3 + j]
                    item[f"tail_ratio_{name}_{c:g}"] = [float(counts.mean() / expect[c]), float(counts.std(ddof=1) / math.sqrt(B) / expect[c])]
                for j, c in enumerate((3.5, 4.0)):
                    counts = rows[:, 9 + j]
                    item[f"radius_ratio_{c:g}"] = [float(counts.mean() / (m * math.exp(-c * c / 2))), float(counts.std(ddof=1) / math.sqrt(B) / (m * math.exp(-c * c / 2)))]
                result["pairs"].append(item)
                print(json.dumps(item), flush=True)
    for key, value in result.items():
        (out / f"check_final_reference_{key}.json").write_text(json.dumps(value, indent=1))


if __name__ == "__main__":
    main()
