"""Summaries and paired contrasts of the main simulation study.

An unfinished run of experiment N is cut to the common completed prefix of its cells.  A metric that is undefined in
every repetition present (power when only all-null cells are done) is left out of the paired contrasts.

    python -m simulations.main_study_finalise --output simulations/results/main_study
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from simulations import core, main_study as runner


def _prefix(reps):
    """Length of the initial run 0, 1, 2, ... present in ``reps``."""
    present = set(int(r) for r in reps)
    k = 0
    while k in present:
        k += 1
    return k


def load(out, experiment):
    """Repetition-level records.  An unfinished neural run is cut to the common completed prefix,
    so that every cell reports the same first fits of its stream."""
    import pandas as pd
    files = sorted((out / experiment / "batches").glob("*.csv"))
    data = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    if experiment == "N":
        planned = {d.cell_id for d in runner.cells("N")}
        done = data.groupby("cell").rep.agg(lambda r: _prefix(r.unique()))
        common = int(done.min()) if set(done.index) == planned else 0
        data = data[data.rep < common]
    return data


def summarise(out, experiment):
    import pandas as pd
    data = load(out, experiment)
    if data.empty:                      # neural run before every cell has completed its first block
        return None
    keys = ["cell", "experiment", "baseline", "calibration", "method", "q"]
    assert not data.duplicated(keys + ["rep"]).any()
    numeric = [c for c in data.columns if c not in keys + ["rep"] and pd.api.types.is_numeric_dtype(data[c])]
    grouped = data.groupby(keys, sort=True)
    summary = grouped[numeric].mean().add_suffix("_mean").join(
        grouped[numeric].sem().add_suffix("_mcse")).join(grouped["rep"].nunique().rename("n_replicates"))
    summary = summary.reset_index()
    design = {d.cell_id: asdict(d) for d in runner.cells(experiment)}
    planned = {cid: d["reps"] for cid, d in design.items()}
    summary["planned_replicates"] = summary.cell.map(planned)
    for column in sorted({k for d in design.values() for k in d} - {"cell_id", "experiment", "reps"}):
        summary["design_" + column] = summary.cell.map(
            lambda cid: json.dumps(design[cid][column]) if isinstance(design[cid][column], (tuple, list))
            else design[cid][column])
    summary.to_csv(out / experiment / "summary.csv", index=False)
    # paired contrasts of the two-stage arm with each other arm, on the same repetitions
    rows = []
    for metric in ("FDP", "power", "R"):
        if data[metric].notna().sum() == 0:
            continue
        wide = data.pivot_table(index=["cell", "baseline", "method", "q", "rep"], columns="calibration", values=metric)
        if "TS" not in wide.columns:
            continue
        for other in [c for c in wide.columns if c != "TS"]:
            diff = (wide["TS"] - wide[other]).dropna()
            for key, x in diff.groupby(level=["cell", "baseline", "method", "q"]):
                rows.append(dict(zip(("cell", "baseline", "method", "q"), key), metric=metric,
                                 contrast=f"TS minus {other}", difference_mean=float(x.mean()),
                                 difference_mcse=float(x.sem()) if len(x) > 1 else float("nan"), n_pairs=int(len(x))))
    pd.DataFrame(rows).to_csv(out / experiment / "paired_differences.csv", index=False)
    failed = sorted(p.name for p in (out / experiment / "batches").glob("*.error.txt"))
    complete = bool((summary.n_replicates == summary.planned_replicates).all()
                    and summary.cell.nunique() == len(design))
    core.write_json(out / experiment / "completion.json",
                    {"complete": complete, "cells": int(summary.cell.nunique()), "planned_cells": len(design),
                     "replications": int(data.drop_duplicates(["cell", "rep"]).shape[0]),
                     "planned_replications": int(sum(planned.values())), "rows": int(len(data)),
                     "minimum_replicates_per_cell": int(summary.n_replicates.min()), "failed_batches": failed})
    return summary


def finalise(out):
    report = []
    for experiment in runner.EXPERIMENTS:
        if not any((out / experiment / "batches").glob("*.csv")):
            continue
        if summarise(out, experiment) is None:
            continue
        check = {"experiment": experiment,
                 "manifest_matches": (json.loads((out / experiment / "manifest.json").read_text())
                                      == json.loads(json.dumps(runner.manifest(experiment))))}
        check.update(json.loads((out / experiment / "completion.json").read_text()))
        report.append(check)
        print(check, flush=True)
    core.write_json(out / "validation.json", {
        "experiments": report,
        "all_manifests_match": all(r["manifest_matches"] for r in report),
        "all_complete": all(r["complete"] for r in report) and len(report) == len(runner.EXPERIMENTS)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="simulations/results/main_study")
    finalise(Path(ap.parse_args().output))


if __name__ == "__main__":
    main()
