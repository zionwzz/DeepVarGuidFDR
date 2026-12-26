"""The study with series of 12 and 24 epochs (Supplementary Section S5.5).

    python3 -I known_truth.py --package <folder with application/ and simulations/> --pools <folder with pool_*.npy> \
        --out <folder> --tables <folder for the reference functions> [--replicates-null 1000] [--replicates-alt 500] [--workers 2]
    python3 -I known_truth.py ... --only-cells 3,17,40 --replicates-null 3000 --cell-offset 70000 --only-two-stage

Cohorts are those of ``cohorts.py`` (two geometries, four innovation laws), with further scenarios in which typical
patients differ: in the log SD only, with correlated level and log-SD effects, and a little
(volhet_weak_null: log-SD effects N(0, 0.12^2); het_weak_null: level effects of SD 0.30 sd0 and log-SD effects
N(0, 0.10^2), independent).

Analyses of one calibration cohort and one screened cohort:

    fs   first stage, group SLOPE
    ns   score-scale reference on the first-stage pairs
    f2   first-stage pair formed with the calibration constants and working correlation of the second stage
    ts   two-stage procedure, group SLOPE at the working level WORKING_Q = 0.9 q
    tsq  the two-stage pairs with group SLOPE at the level q itself

Random streams: (SEED, offset + cell, replicate), cell = index of (geometry, law, scenario); offset 60000 in the
main run and 70000 when configurations are run again with fresh cohorts.
One file per cell is written as soon as the cell is finished; an existing file is not recomputed.
"""
from __future__ import annotations

import argparse, json, math, os, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

SEED, CELL_OFFSET, Q = 20261129, 60000, 0.05
WORKING_Q = 0.045          # level at which group SLOPE is run on the two-stage pairs: 0.9 q
EXTRA = {"volhet_null": (0.0, 0.40, 0.0, False), "corr_null": (1.25, 0.40, -0.4, False), "corr_out": (1.25, 0.40, -0.4, True),
         "volhet_weak_null": (0.0, 0.12, 0.0, False), "het_weak_null": (0.30, 0.10, 0.0, False)}
ANALYSES = ("fs", "ns", "f2", "ts", "tsq")
STATE = {}


def setup(package, pools, tables=None):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    if tables:
        os.environ["PREDICTIVE_CACHE"] = str(tables)
    import cohorts as gen
    gen.setup(package, pools)
    from simulations.two_stage import score_scale_pairs
    import predictive_reference as pr
    import rosenblatt_pairs as rp
    import stage1_reference as s1
    STATE.update(gen=gen, score_scale_pairs=score_scale_pairs, rp=rp, pr=pr, s1=s1, **gen.STATE)


def setup_worker(package, pools, tables, cell_offset, only_two_stage=False):
    setup(package, pools, tables)
    STATE["cell_offset"] = cell_offset
    STATE["only_two_stage"] = only_two_stage


def scenarios(gen):
    return tuple(gen.SCENARIOS) + tuple(EXTRA)


def effects(rng, scenario, g):
    """True effects of one cohort: (a, c, kind)."""
    gen = STATE["gen"]
    if scenario not in EXTRA:
        return gen.effects(rng, scenario, g)
    k_a, tau_c, r, outliers = EXTRA[scenario]
    m, tau_a = g["m"], k_a * g["sd0"]
    kind = np.array(["null"] * m, dtype=object)
    z1, z2 = rng.normal(size=m), rng.normal(size=m)
    c = tau_c * z1
    a = tau_a * (r * z1 + math.sqrt(1 - r * r) * z2)
    if outliers:
        out = rng.choice(m, size=int(round(gen.OUTLIER_SHARE * m)), replace=False)
        half = out.size // 2
        a[out[:half]] = rng.choice([-1.0, 1.0], half) * gen.OUTLIER_LEVEL_K * tau_a
        kind[out[:half]] = "level"
        c[out[half:]] = rng.choice([-1.0, 1.0], out.size - half) * gen.OUTLIER_VOL_K * tau_c
        kind[out[half:]] = "volatility"
    return a, c, kind


def cohort(rng, law, scenario, g):
    gen = STATE["gen"]
    m, n, rho = g["m"], g["n"], g["rho"]
    a, c, kind = effects(rng, scenario, g)
    eta = gen.innovations(rng, law, (m, n))
    e = np.empty((m, n))
    e[:, 0] = eta[:, 0]
    for t in range(1, n):
        e[:, t] = rho * e[:, t - 1] + math.sqrt(1 - rho**2) * eta[:, t]
    mu = 95 + rng.normal(0, 0.5, (m, n))
    sd = g["sd0"] * np.exp(rng.normal(0, 0.1, (m, n)))
    y = mu + a[:, None] + sd * np.exp(c)[:, None] * e
    return {"y": y, "mu": mu, "sd": sd, "kind": kind}


def screen(cal, test, q=Q, working_q=None):
    """The four analyses for one calibration and one screened cohort."""
    S = STATE
    app, pre, ep, lib, rp, pr, s1 = S["app"], S["prewhiten"], S["exact_pairs"], S["gen"], S["rp"], S["pr"], S["s1"]
    working_q = WORKING_Q if working_q is None else working_q
    pats = [{"y": y, "mu": mu, "sd": sd} for y, mu, sd in zip(cal["y"], cal["mu"], cal["sd"])]
    m = test["y"].shape[0]
    lam = S["penalties"](m, q)
    select = lambda pairs, lam=lam: np.linalg.norm(S["group_slope"](pairs, lam), axis=1) > 0
    out, info = {}, {}
    white = lambda d, r: (pre((d["y"] - d["mu"]) / d["sd"], r), pre(1.0 / d["sd"], r))
    rho = float("nan")
    if not S.get("only_two_stage"):
        # the first stage and the score-scale reference
        rho = app._rho_from_calibration(pats)
        Vc, Wc = white(cal, rho); V, W = white(test, rho)
        ns = S["NS"]([row[None, :] for row in Vc])
        first_c, first_t = lib.first_stage_pair(Vc, Wc, ns, ep), lib.first_stage_pair(V, W, ns, ep)
        out["fs"] = select(first_t)
        out["ns"] = select(S["score_scale_pairs"](first_c, first_t)[0])
    # the first stage with the calibration constants and working correlation of the second stage
    rho2 = s1.rho_from_calibration(pats)
    Vc, Wc = white(cal, rho2); V, W = white(test, rho2)
    ns2 = s1.ShrunkenCalibration([row for row in Vc])
    if not S.get("only_two_stage"):
        out["f2"] = select(lib.first_stage_pair(V, W, ns2, ep))
    # the second stage
    rc, rt, detail = rp.rosenblatt_pairs(Vc, Wc, V, W, ns2, S["fit"], ep)
    final, refs = pr.final_pairs_predictive(rc, rt, S["fit"])
    out["ts"] = select(final, S["penalties"](m, working_q))
    out["tsq"] = select(final)
    p = detail["prelim"]
    info.update(rho_stage1=rho, rho_stage2=rho2, B_a=ns2.report["B_a"], B_c=ns2.report["B_c"],
                tau_a=p["a"]["tau"], tau_c=p["c"]["tau"], tau_mix=p["c"]["tau_mix"], integrated_c=float(p["c"]["integrated"]),
                r=p["a"].get("r", 0.0), beta=refs["fits"][0].get("beta", float("nan")), s_a=refs["fits"][0]["s"], s_c=refs["fits"][1]["s"])
    return out, info


def one_replicate(task):
    cell, geometry, law, scenario, rep = task
    g = STATE["gen"].GEOMETRIES[geometry]
    rng = np.random.default_rng([SEED, STATE.get("cell_offset", CELL_OFFSET) + cell, rep])
    cal, test = cohort(rng, law, scenario, g), cohort(rng, law, scenario, g)
    sel, info = screen(cal, test)
    kind = test["kind"]
    null, lev, vol = kind == "null", kind == "level", kind == "volatility"
    rows = []
    for name in ANALYSES:
        if name not in sel:
            continue
        s = sel[name]
        n_sel, n_false = int(s.sum()), int((s & null).sum())
        rows.append({"cell": cell, "geometry": geometry, "law": law, "scenario": scenario, "replicate": rep, "analysis": name,
                     "selected": n_sel, "false": n_false, "any_false": int(n_false > 0), "fdp": n_false / max(n_sel, 1),
                     "level_nonnull": int(lev.sum()), "level_found": int((s & lev).sum()),
                     "vol_nonnull": int(vol.sum()), "vol_found": int((s & vol).sum()), **(info if name == "ts" else {})})
    return rows


def warm_tables():
    """Pivot tables for the reference-set sizes of the study, computed once before the workers start."""
    gen, pr = STATE["gen"], STATE["pr"]
    for g in gen.GEOMETRIES.values():
        for regression in (False, True):
            pr.table(2 * g["m"], STATE["fit"], regression)


def self_test():
    gen = STATE["gen"]
    g = gen.GEOMETRIES["epochs24"]
    rng = np.random.default_rng([SEED, 1])
    big = dict(g, m=200_000)
    a, c, kind = effects(rng, "volhet_weak_null", big)
    assert np.all(a == 0) and abs(c.std() / 0.12 - 1) < 0.01 and np.all(kind == "null")
    a, c, kind = effects(rng, "het_weak_null", big)
    assert abs(a.std() / (0.30 * g["sd0"]) - 1) < 0.01 and abs(c.std() / 0.10 - 1) < 0.01 and abs(np.corrcoef(a, c)[0, 1]) < 0.01
    a, c, kind = effects(rng, "corr_null", big)
    assert abs(np.corrcoef(a, c)[0, 1] + 0.4) < 0.01
    print("known_truth self-test passed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", required=True)
    ap.add_argument("--pools", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tables", required=True)
    ap.add_argument("--replicates-null", type=int, default=1000)
    ap.add_argument("--replicates-alt", type=int, default=500)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--cell-offset", type=int, default=CELL_OFFSET)
    ap.add_argument("--only-cells", default="")
    ap.add_argument("--only-two-stage", action="store_true", help="skip fs, ns and f2 (configurations run again)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--time-only", action="store_true")
    a = ap.parse_args()
    setup(a.package, a.pools, a.tables)
    STATE["cell_offset"] = a.cell_offset
    STATE["only_two_stage"] = a.only_two_stage
    gen = STATE["gen"]
    if a.self_test:
        self_test()
        return
    cells = [(g, law, sc) for g in gen.GEOMETRIES for law in gen.LAWS for sc in scenarios(gen)]
    warm_tables()
    if a.time_only:
        for geometry, scenario in (("epochs24", "hom_null"), ("epochs24", "corr_out"), ("epochs12", "het_strong_null")):
            t = time.time()
            for k in range(6):
                one_replicate((0, geometry, "pool_resp", scenario, k))
            print(f"seconds per replicate, {geometry} {scenario}: {(time.time() - t) / 6:.2f}")
        return
    only = {int(x) for x in a.only_cells.split(",") if x}
    out = Path(a.out)
    (out / "cells").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with Pool(a.workers, initializer=setup_worker, initargs=(a.package, a.pools, a.tables, a.cell_offset, a.only_two_stage)) as pool:
        for i, (g, law, sc) in enumerate(cells):
            if only and i not in only:
                continue
            target = out / "cells" / f"cell_{i:02d}.csv"
            if target.exists():
                continue
            reps = a.replicates_null if sc.endswith("null") else a.replicates_alt
            rows = [r for part in pool.imap_unordered(one_replicate, [(i, g, law, sc, r) for r in range(reps)], chunksize=10) for r in part]
            pd.DataFrame(rows).sort_values(["replicate", "analysis"]).to_csv(str(target) + ".tmp", index=False)
            Path(str(target) + ".tmp").rename(target)
            with open(out / "progress.log", "a") as log:
                log.write(f"cell {i:02d} {g} {law} {sc}: {reps} replicates, {time.time() - t0:.0f} s since start\n")
    (out / "manifest.json").write_text(json.dumps({
        "seed": [SEED, "cell + %d" % a.cell_offset, "replicate"], "q": Q, "working_q": WORKING_Q, "geometries": gen.GEOMETRIES,
        "laws": list(gen.LAWS), "scenarios": list(scenarios(gen)), "extra": {k: list(v) for k, v in EXTRA.items()}, "bulk_sd": gen.HET,
        "outliers": [gen.OUTLIER_SHARE, gen.OUTLIER_LEVEL_K, gen.OUTLIER_VOL_K], "sparse": [gen.SPARSE_SHARE, gen.SPARSE_K],
        "replicates_null": a.replicates_null, "replicates_alt": a.replicates_alt, "cells": [list(c) for c in cells],
        "only_cells": sorted(only), "only_two_stage": bool(a.only_two_stage), "analyses": list(ANALYSES)}, indent=2))
    print("done", len(only) if only else len(cells), "cells")


if __name__ == "__main__":
    main()
