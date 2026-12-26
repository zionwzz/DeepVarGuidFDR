"""CinC 2019 cohort with series of different lengths and rotation splits.

Same data, patients, variables and blocks as application/cinc2019/prepare_cinc.py, with two changes:

  1. Eligibility without a fixed window.  A patient is eligible if heart rate, mean arterial pressure, oxygen
     saturation, respiratory rate, age, sex, hours in the unit and time from hospital admission are all recorded
     for at least MIN_HOURS consecutive hours (default 12); the first such run is the patient's series and is kept
     whole, so series lengths differ between patients.
  2. Rotation.  Within each block the patients are put in a random order (seed 20261120 and the block) and cut into
     five folds; in rotation r fold r is screened, fold r+1 (mod 5) is the calibration cohort and the other three
     folds train the networks.  Every eligible patient is screened exactly once.

Every record of the CinC 2019 data is a stay in an intensive-care unit.

Blocks: the eligible patients of a hospital system are divided at random (seed 20261124) into
floor(N / 1010 + 0.5) blocks, as in prepare_cinc.py.

    python3 build_cinc_mixed.py --data <folder with training_setA and training_setB> --out <work>

Writes in <work>: blocks/<block>/cohort.csv (input of fit_population.py), blocks_manifest.csv, cohort_summary.json,
patients/<A|B>.csv (per patient: hours recorded, first hour and length of the series, FiO2 charted, sepsis label at
any hour and its first hour; patient level, stays in the working folder).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "cinc2019"))
sys.path.insert(0, str(HERE / "application"))
import prepare_cinc as pc    # noqa: E402

RESPONSE, COVARIATES = "Resp", ["HR", "MAP", "O2Sat", "Age", "Gender", "ICULOS", "HospAdmTime"]
FOLDS, SPLIT_SEED = 5, 20261120


def series(epochs, min_hours):
    """First run of at least min_hours consecutive hours with every variable recorded, kept whole."""
    needed = [RESPONSE, *COVARIATES]
    complete = epochs.dropna(subset=needed).sort_values(["patient_id", "hour"], kind="stable")
    new_run = complete.groupby("patient_id", sort=False).hour.diff().ne(1)
    run = new_run.groupby(complete.patient_id, sort=False).cumsum()
    length = complete.groupby([complete.patient_id, run], sort=False).hour.transform("size")
    ok = complete[length >= min_hours].copy()
    ok["_run"] = run[length >= min_hours]
    ok = ok[ok._run == ok.groupby("patient_id", sort=False)._run.transform("min")].drop(columns="_run")
    ok["epoch"] = ok.groupby("patient_id", sort=False).cumcount()
    return ok


def rotation(patients, block_index):
    order = np.random.default_rng([SPLIT_SEED, block_index]).permutation(np.sort(np.asarray(patients)))
    fold = np.empty(len(order), int)
    for k, part in enumerate(np.array_split(np.arange(len(order)), FOLDS)):
        fold[part] = k
    rows = [(r, p, "test" if f == r else "calibration" if f == (r + 1) % FOLDS else "train")
            for r in range(FOLDS) for p, f in zip(order, fold)]
    return pd.DataFrame(rows, columns=["split", "patient_id", "role"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-hours", type=int, default=12)
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    problems = pc.check_files(data, json.loads((HERE / "cinc2019" / "data_manifest.json").read_text()))
    if problems:
        raise SystemExit(f"the data files are not those of the manifest: {problems}")
    roles = pd.read_csv(HERE / "cinc2019" / "design_roles_setB.csv")
    members = {"B": sorted(roles.loc[roles.role == "locked", "patient_id"]),
               "A": sorted(f.stem for f in (data / "training_setA").glob("*.psv"))}
    (out / "patients").mkdir(exist_ok=True)
    manifest, summary = [], {}
    block_index = 0
    for hospital in ("B", "A"):
        table = pc.read_patients(data, hospital, members[hospital])
        epochs = table[["patient_id", "hour", RESPONSE, *COVARIATES]]
        run = series(epochs, a.min_hours)
        first = run.groupby("patient_id").hour.min().rename("run_first_hour")
        length = run.groupby("patient_id").size().rename("run_hours")
        g = table.groupby("patient_id")
        info = pd.DataFrame({"n_hours": g.size(), "run_first_hour": first, "run_hours": length,
                             "fio2_charted": g.FiO2.apply(lambda v: bool(v.notna().any())),
                             "sepsis_ever": g.SepsisLabel.max().astype(int),
                             "first_label_hour": table[table.SepsisLabel == 1].groupby("patient_id").hour.min()})
        info.index.name = "patient_id"
        blocks = pc.partition(first.index.to_numpy(), hospital)
        block_of = {p: f"{hospital}{k}" for k, part in blocks.items() for p in part}
        info.insert(0, "block", pd.Series(block_of).reindex(info.index))
        info.reset_index().to_csv(out / "patients" / f"{hospital}.csv", index=False)
        lens = length.to_numpy()
        summary[hospital] = {"patients_read": int(table.patient_id.nunique()), "patients_eligible": int(len(first)),
                             "blocks": len(blocks), "block_sizes": [int(len(v)) for v in blocks.values()],
                             "series_hours": {"min": int(lens.min()), "q25": float(np.quantile(lens, .25)), "median": float(np.median(lens)),
                                              "q75": float(np.quantile(lens, .75)), "max": int(lens.max()),
                                              "at_least_24": int((lens >= 24).sum()), "at_least_48": int((lens >= 48).sum())}}
        for k, part in blocks.items():
            block = f"{hospital}{k}"
            folder = out / "blocks" / block
            folder.mkdir(parents=True, exist_ok=True)
            splits = rotation(part, block_index)
            block_index += 1
            cohort = splits.merge(run.rename(columns={RESPONSE: "y"}).drop(columns="hour"), on="patient_id", how="left",
                                  validate="many_to_many")
            cohort = cohort[["split", "role", "patient_id", "epoch", "y", *COVARIATES]].sort_values(
                ["split", "role", "patient_id", "epoch"], kind="stable")
            cohort.to_csv(folder / "cohort.csv", index=False)
            test = splits[splits.role == "test"].patient_id
            assert test.is_unique and set(test) == set(part), "rotation: every patient is screened once"
            manifest.append({"block": block, "hospital": hospital, "eligible": int(len(part)),
                             "screened_per_rotation": sorted(set(int(v) for v in splits[splits.role == "test"].groupby("split").size())),
                             "calibration_per_rotation": sorted(set(int(v) for v in splits[splits.role == "calibration"].groupby("split").size()))})
    pd.DataFrame(manifest).to_csv(out / "blocks_manifest.csv", index=False)
    (out / "cohort_summary.json").write_text(json.dumps({"min_hours": a.min_hours, "folds": FOLDS, "split_seed": SPLIT_SEED,
                                                         "block_seed": pc.SEED, "target": pc.TARGET, "hospitals": summary}, indent=2))
    print(json.dumps(summary, indent=2))
    print(pd.DataFrame(manifest).to_string(index=False))


if __name__ == "__main__":
    main()
