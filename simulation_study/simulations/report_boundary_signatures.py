"""Displays of the paper from the three experiments that do not involve the two-stage calibration.

    boundary experiment      records simulations/results/boundary_experiment (runner simulations/boundary_experiment.py):
                             the figure of the boundary experiment, the table of the three directions of departure and
                             every cell at both nominal levels
    reported signatures      records simulations/results/signature_experiment (runner simulations/signature_experiment.py):
                             the table that compares the signatures of group SLOPE with the raw effects of the patients
                             selected by the BH procedure
    null tails of the radius simulations/figure_null_tails.py, which draws its own figure and writes
                             simulations/results/null_tails.csv

    python3 -m simulations.report_boundary_signatures --out report_boundary_signatures

writes in <out>:
    figures/task_boundary.pdf, .png      figure of the boundary experiment
    tab_task_directions.tex              power by direction of departure at m = 2000, beta = 0.5
    tab_signature_comparison.tex         estimation error and repeatability of the reported signatures
    boundary_all_cells.csv               every cell of the boundary experiment, both nominal levels, three procedures
    numbers.json                         the numbers that the paper quotes from these experiments

The figure function and the two tables of the paper are those of report_boundary.py and report_signatures.py, called on
these two sets of records only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from simulations import report_signatures as rsig
from simulations import report_boundary as rbnd

ROOT = Path(__file__).resolve().parents[1]
RATIOS = (0.5, 0.8, 1.0, 1.2, 1.5, 2.0, 3.0)


def all_cells(D):
    """One row per cell, nominal level and procedure: power, FDP and FDP plus FNR in per cent, with standard errors."""
    d = D[D.calibration == "analytic"].copy()
    cell = d.cell.str.extract(r"B_m(?P<m>\d+)_b(?P<beta>[0-9.]+)_x(?P<ratio>[0-9.]+)(?:_(?P<direction>level|scale))?")
    d["m"], d["beta"], d["r_over_beta"] = cell.m.astype(int), cell.beta.astype(float), cell.ratio.astype(float)
    d["direction"] = cell.direction.fillna("joint")
    keep = {"FDP_mean": "FDR", "FDP_mcse": "FDR_se", "power_mean": "power", "power_mcse": "power_se",
            "risk_mean": "FDP_plus_FNR", "risk_mcse": "FDP_plus_FNR_se"}
    out = d[["m", "beta", "r_over_beta", "direction", "q", "method"] + list(keep)].rename(columns=keep)
    out[list(keep.values())] = (100 * out[list(keep.values())]).round(2)
    return out.sort_values(["direction", "m", "beta", "r_over_beta", "q", "method"]).reset_index(drop=True)


def numbers(D, A):
    power = lambda cell, method: round(100 * float(rbnd.row(D, cell, "analytic", method, 0.1).power_mean), 1)
    cell = lambda m, ratio, direction="": f"B_m{m}_b0.5_x{ratio}" + (f"_{direction}" if direction else "")
    n = {"boundary": {
            "cells": int(D.cell.nunique()),
            "m2000_beta0.5_ratio2": {k: {m: power(cell(2000, 2.0, d), m) for m in ("GS", "BH", "Union")}
                                    for k, d in (("joint", ""), ("level", "level"), ("scale", "scale"))},
            "GS_power_beta0.5_by_m": {str(r): [power(cell(m, r), "GS") for m in (500, 2000, 20000)] for r in (0.5, 1.0, 2.0)},
            "largest_gap_GS_BH_power_joint_grid": round(100 * max(
                abs(float(rbnd.row(D, f"B_m{m}_b{b}_x{x}", "analytic", "GS", 0.1).power_mean)
                    - float(rbnd.row(D, f"B_m{m}_b{b}_x{x}", "analytic", "BH", 0.1).power_mean))
                for m in (500, 2000, 20000) for b in (0.3, 0.5, 0.7) for x in RATIOS), 2)},
         "signatures": {law: {m: {"all_loss": round(float(rsig.row(A, "A_silu64_" + law, m, baseline="learned").joint_mse_mean), 3)}
                              for m in ("NS-GS", "NS-BH")} for law in ("gauss", "t5")}}
    return n


def signature_table(A):
    """The table of the paper on the reported signatures."""
    tables = rsig.main_tables(A)
    start = tables.index(r"\begin{table}", tables.index("tab:application-simulation"))
    return tables[start:]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="report_boundary_signatures")
    a = ap.parse_args(argv)
    out = Path(a.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    D = pd.read_csv(ROOT / "simulations/results/boundary_experiment/summary.csv")
    A = pd.read_csv(ROOT / "simulations/results/signature_experiment/summary.csv")
    keep = rbnd.ROOT
    try:
        rbnd.ROOT = out                               # rbnd.save writes to ROOT / "figures"
        rbnd.boundary_figure(D)
    finally:
        rbnd.ROOT = keep
    (out / "tab_task_directions.tex").write_text(rbnd.direction_table(D) + "\n")
    (out / "tab_signature_comparison.tex").write_text(signature_table(A) + "\n")
    all_cells(D).to_csv(out / "boundary_all_cells.csv", index=False)
    n = numbers(D, A)
    (out / "numbers.json").write_text(json.dumps(n, indent=1) + "\n")
    print(json.dumps(n, indent=1))


if __name__ == "__main__":
    main()
