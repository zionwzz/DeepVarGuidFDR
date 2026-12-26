"""Per-configuration summary of the study with series of 12 and 24 epochs, from the files written by known_truth.py.

    python3 summarise_cells.py --cells <out>/main/cells --out <results folder>                         (88 configurations)
    python3 summarise_cells.py --cells <out>/replication/cells --out <results folder> --replication    (those run again)

Writes configurations.csv (or replication.csv): one row per configuration and analysis, with the number of cohorts, the
error quantity and its standard error (probability of any selection where no patient is nonnull, mean false discovery
proportion otherwise), the mean number of selections, and the departures found by kind.  The first call also prints the
configurations to run again: those with the five largest estimates of the two-stage procedure (ts) and with the five
largest of the same pairs at the level q (tsq), among the configurations without nonnull patients.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

TOP = 5


def read_cells(folder):
    files = sorted(Path(folder).glob("cell_*.csv"))
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d["null_cell"] = d.scenario.str.endswith("null")
    d["quantity"] = np.where(d.null_cell, d.any_false, d.fdp)
    g = d.groupby(["cell", "geometry", "law", "scenario", "analysis"], sort=False)
    cells = g.agg(replicates=("quantity", "size"), quantity=("quantity", "mean"), se=("quantity", "sem"), mean_selected=("selected", "mean"),
                  level_found=("level_found", "sum"), level_nonnull=("level_nonnull", "sum"), vol_found=("vol_found", "sum"),
                  vol_nonnull=("vol_nonnull", "sum")).reset_index()
    cells["level_power"] = cells.level_found / cells.level_nonnull.where(cells.level_nonnull > 0)
    cells["vol_power"] = cells.vol_found / cells.vol_nonnull.where(cells.vol_nonnull > 0)
    return cells, len(files)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--replication", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cells, n_files = read_cells(a.cells)
    if a.replication:
        cells[cells.analysis.isin(["ts", "tsq"])].to_csv(out / "replication.csv", index=False)
        print(n_files, "configurations run again")
        return
    cells.to_csv(out / "configurations.csv", index=False)
    null = cells[cells.scenario.str.endswith("null")]
    again = set()
    for analysis in ("ts", "tsq"):
        x = null[null.analysis == analysis].sort_values(["quantity", "cell"], ascending=[False, True]).head(TOP)
        again |= set(int(c) for c in x.cell)
    print(n_files, "configurations; to run again:", ",".join(str(c) for c in sorted(again)))


if __name__ == "__main__":
    main()
