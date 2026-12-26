"""Step 1 of the application workflow: eligible cohort and patient-disjoint splits.

Input: an epoch table with one row per patient and epoch (CSV or parquet), and a
JSON settings file (config_run.json for the application of the paper).  The epoch table must already contain the
response and the covariates of the population networks; building them from the
raw recordings is specific to each data set and is not done here.

What this script does:

  1. Rows with a missing response or covariate are dropped; they break a run.
  2. Each patient's rows are ordered by the epoch index and cut into runs of
     consecutive indices.  The earliest run with at least n_epochs epochs is the
     patient's index run, and its first n_epochs epochs are kept.  Patients
     without such a run are excluded and counted.
  3. Patients are divided into training, calibration and test (screening)
     cohorts, n_splits times, either at random with the seed of the settings
     file or as given in a splits file (columns split, patient_id, role).

Output, in --out:

    cohort.csv           split, role, patient_id, epoch, y, covariates[, subgroup]
    cohort_report.json   counts, exclusions and the settings used

    python application/prepare_cohort.py --epochs epochs.csv --config config_run.json --out work
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROLES = ("train", "calibration", "test")


def read_table(path):
    path = str(path)
    return pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path)


def load_config(path):
    cfg = json.loads(Path(path).read_text())
    for key in ("patient_id", "epoch", "response", "covariates", "n_epochs", "n_splits", "sizes", "seed"):
        if key not in cfg:
            raise ValueError(f"settings file lacks '{key}'")
    if not cfg["covariates"]:
        raise ValueError("at least one covariate is needed for the population networks")
    if cfg["n_epochs"] < 4:
        raise ValueError("n_epochs must be at least 4")
    if set(cfg["sizes"]) != set(ROLES):
        raise ValueError("sizes must give train, calibration and test")
    return cfg


def index_runs(table, cfg):
    """First n_epochs epochs of each patient's earliest sufficiently long run of consecutive epochs."""
    pid, epoch, n = cfg["patient_id"], cfg["epoch"], int(cfg["n_epochs"])
    needed = [pid, epoch, cfg["response"], *cfg["covariates"]]
    missing = [c for c in needed if c not in table.columns]
    if missing:
        raise ValueError(f"epoch table lacks columns {missing}")
    if not np.issubdtype(table[epoch].dtype, np.integer):
        raise ValueError("the epoch column must hold integers; consecutive integers form a run")
    keep = needed + ([cfg["subgroup"]] if cfg.get("subgroup") else [])
    complete = table[keep].dropna(subset=needed)
    if complete.duplicated([pid, epoch]).any():
        raise ValueError("a patient has two rows for the same epoch")
    complete = complete.sort_values([pid, epoch], kind="stable")
    new_run = complete.groupby(pid, sort=False)[epoch].diff().ne(1)
    run = new_run.groupby(complete[pid], sort=False).cumsum()
    length = complete.groupby([complete[pid], run], sort=False)[epoch].transform("size")
    eligible = complete[length >= n].copy()
    eligible["_run"] = run[length >= n]
    first_run = eligible.groupby(pid, sort=False)["_run"].transform("min")
    eligible = eligible[eligible["_run"] == first_run]
    eligible = eligible[eligible.groupby(pid, sort=False).cumcount() < n].copy()
    eligible["epoch_in_run"] = eligible.groupby(pid, sort=False).cumcount()
    report = {"rows_read": int(len(table)), "rows_with_missing_values": int(len(table) - len(complete)),
              "patients_read": int(table[pid].nunique()), "patients_eligible": int(eligible[pid].nunique()),
              "patients_without_eligible_run": int(table[pid].nunique() - eligible[pid].nunique())}
    return eligible.drop(columns="_run"), report


def random_splits(patients, cfg):
    sizes = {role: int(cfg["sizes"][role]) for role in ROLES}
    if sum(sizes.values()) > len(patients):
        raise ValueError(f"the cohort sizes need {sum(sizes.values())} patients; {len(patients)} are eligible")
    patients = np.sort(np.asarray(patients))
    rows = []
    for split in range(int(cfg["n_splits"])):
        order = np.random.default_rng([int(cfg["seed"]), split]).permutation(patients)
        start = 0
        for role in ROLES:
            rows += [(split, p, role) for p in order[start:start + sizes[role]]]
            start += sizes[role]
    return pd.DataFrame(rows, columns=["split", "patient_id", "role"])


def given_splits(path, patients):
    splits = read_table(path)[["split", "patient_id", "role"]]
    if not set(splits.role) <= set(ROLES):
        raise ValueError(f"roles in the splits file must be among {ROLES}")
    if splits.duplicated(["split", "patient_id"]).any():
        raise ValueError("a patient has two roles within one split")
    unknown = set(splits.patient_id) - set(patients)
    if unknown:
        raise ValueError(f"{len(unknown)} patients of the splits file are not eligible, for example {sorted(unknown)[:3]}")
    return splits


def build(table, cfg, splits_file=None):
    eligible, report = index_runs(table, cfg)
    pid = cfg["patient_id"]
    eligible = eligible.rename(columns={pid: "patient_id", cfg["response"]: "y"})
    if cfg.get("subgroup"):
        eligible = eligible.rename(columns={cfg["subgroup"]: "subgroup"})
    eligible = eligible.drop(columns=cfg["epoch"]).rename(columns={"epoch_in_run": "epoch"})
    patients = eligible.patient_id.unique()
    splits = given_splits(splits_file, patients) if splits_file else random_splits(patients, cfg)
    cohort = splits.merge(eligible, on="patient_id", how="left", validate="many_to_many")
    columns = ["split", "role", "patient_id", "epoch", "y", *cfg["covariates"]]
    if "subgroup" in cohort.columns:
        columns.append("subgroup")
    cohort = cohort[columns].sort_values(["split", "role", "patient_id", "epoch"], kind="stable")
    counts = splits.groupby(["split", "role"]).size().unstack("role")
    report.update({"splits": int(splits.split.nunique()), "splits_source": "file" if splits_file else "random",
                   "patients_per_role": {role: sorted(set(int(x) for x in counts[role])) for role in counts.columns},
                   "epochs_per_patient": int(cfg["n_epochs"]), "settings": cfg})
    return cohort, report


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--epochs", required=True, help="epoch table (CSV or parquet)")
    ap.add_argument("--config", required=True, help="JSON settings file")
    ap.add_argument("--out", required=True, help="working folder")
    ap.add_argument("--splits-file", help="existing splits (split, patient_id, role) to use instead of random ones")
    a = ap.parse_args()
    cfg = load_config(a.config)
    cohort, report = build(read_table(a.epochs), cfg, a.splits_file)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cohort.to_csv(out / "cohort.csv", index=False)
    (out / "cohort_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "settings"}, indent=2))


if __name__ == "__main__":
    main()
