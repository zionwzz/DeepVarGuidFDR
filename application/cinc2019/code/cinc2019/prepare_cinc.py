"""Step 1 of the CinC 2019 application: analysis patients, eligibility and blocks.

Reads the training sets of the PhysioNet/Computing in Cardiology Challenge 2019
(doi:10.13026/v64v-d857; one .psv file per patient, one row per hour in the unit) and writes
what the paper's workflow needs.  No measurement is summarised and no label is used here.

  1. File check.  The files are compared with data_manifest.json (number of files and a
     SHA-256 over the file names and their hashes).  A different copy stops the run unless
     --allow-different-files is given.
  2. Analysis patients.  Hospital system A: every patient of training_setA.  Hospital system
     B: the patients of training_setB with role "locked" in design_roles_setB.csv.  The other
     10 000 patients of training_setB were used to choose the design and are never read here.
  3. Epoch table.  hour = row number within the patient's file (rows are consecutive hours);
     response and covariates of the design; missing values kept, so that
     application/prepare_cohort.py applies its own rule.
  4. Eligibility.  A patient is eligible if heart rate, mean arterial pressure, oxygen
     saturation, respiratory rate, age, sex, hours in the unit and time from hospital
     admission are all recorded for 24 consecutive hours; the first such run is the patient's
     window (prepare_cohort.index_runs).
  5. Blocks.  The eligible patients of a hospital system are divided at random (seed
     20261124) into blocks of about 1010 patients: number of blocks = floor(N / 1010 + 0.5),
     sizes differing by at most one.  Each block is then analysed on its own.

    python application/cinc2019/prepare_cinc.py --data <folder with training_setA and training_setB> --out <work>

Writes, in <work>:

    blocks/<block>/epochs.csv     epoch table of the block (input of application/prepare_cohort.py)
    blocks_manifest.csv           block, hospital system, number of eligible patients
    cohort_summary.json           patients read and eligible, block sizes, the rule
    patients/<A|B>.csv            per patient: hours recorded, first hour of the window, whether
                                  FiO2 is charted, sepsis label at any hour and its first hour
                                  (the two label columns are read only by outcome_test.py)
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import prepare_cohort  # noqa: E402  (the paper's step 1)

SEED = 20261124
TARGET = 1010          # mean number of eligible patients of the two design samples (1015 and 1004)
MINIMUM = 400          # a hospital system with fewer eligible patients is not analysed
HOSPITAL_INDEX = {"B": 0, "A": 1}
FOLDER = {"A": "training_setA", "B": "training_setB"}
VARIABLES = ["HR", "MAP", "O2Sat", "Resp", "Age", "Gender", "ICULOS", "HospAdmTime"]
ELIGIBILITY = {"patient_id": "patient_id", "epoch": "hour", "response": "HR",
               "covariates": ["MAP", "O2Sat", "Resp", "Age", "Gender", "ICULOS", "HospAdmTime"], "n_epochs": 24}


def check_files(data, manifest):
    """Compare the two folders with the manifest; returns a list of differences (empty if none)."""
    problems = []
    for name in ("training_setA", "training_setB"):
        files = sorted((data / name).glob("*.psv"))
        digest = hashlib.sha256()
        for f in files:
            digest.update(f.name.encode() + b" " + hashlib.sha256(f.read_bytes()).hexdigest().encode() + b"\n")
        if len(files) != manifest[name]["files"]:
            problems.append(f"{name}: {len(files)} files, the manifest has {manifest[name]['files']}")
        elif digest.hexdigest() != manifest[name]["sha256_of_manifest"]:
            problems.append(f"{name}: the files differ from those of the manifest")
    return problems


def partition(eligible, hospital, target=TARGET, minimum=MINIMUM, seed=SEED):
    """Blocks of eligible patients: {block number: sorted identifiers}; empty if the hospital system is too small."""
    ids = np.sort(np.asarray(eligible))
    if ids.size < minimum:
        return {}
    blocks = max(1, int(np.floor(ids.size / target + 0.5)))
    order = np.random.default_rng([seed, 9, HOSPITAL_INDEX[hospital]]).permutation(ids)
    return {k + 1: np.sort(part) for k, part in enumerate(np.array_split(order, blocks))}


def read_patients(data, hospital, members):
    parts = []
    for pid in members:
        d = pd.read_csv(data / FOLDER[hospital] / f"{pid}.psv", sep="|")
        d.insert(0, "hour", range(len(d)))            # rows are consecutive hours in the unit
        d.insert(0, "patient_id", pid)
        parts.append(d[["patient_id", "hour", *VARIABLES, "FiO2", "SepsisLabel"]])
    return pd.concat(parts, ignore_index=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True, help="folder holding training_setA and training_setB")
    ap.add_argument("--out", required=True, help="working folder")
    ap.add_argument("--roles", default=str(HERE / "design_roles_setB.csv"))
    ap.add_argument("--manifest", default=str(HERE / "data_manifest.json"))
    ap.add_argument("--allow-different-files", action="store_true",
                    help="continue although the files differ from the manifest (the results may then differ)")
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    problems = check_files(data, json.loads(Path(a.manifest).read_text()))
    for p in problems:
        print("file check:", p)
    if problems and not a.allow_different_files:
        raise SystemExit("the data files are not those of the manifest; nothing was read (see --allow-different-files)")
    if not problems:
        print("file check: both folders agree with the manifest")
    roles = pd.read_csv(a.roles)
    members = {"B": sorted(roles.loc[roles.role == "locked", "patient_id"]),
               "A": sorted(f.stem for f in (data / "training_setA").glob("*.psv"))}
    manifest, summary = [], {}
    (out / "patients").mkdir(exist_ok=True)
    for hospital in ("B", "A"):
        table = read_patients(data, hospital, members[hospital])
        epochs = table[["patient_id", "hour", *VARIABLES]]
        run, report = prepare_cohort.index_runs(epochs, ELIGIBILITY)
        first = run.groupby("patient_id").hour.min().rename("run_first_hour")
        g = table.groupby("patient_id")
        info = pd.DataFrame({"n_hours": g.size(), "run_first_hour": first,
                             "fio2_charted": g.FiO2.apply(lambda v: bool(v.notna().any())),
                             "sepsis_ever": g.SepsisLabel.max().astype(int),
                             "first_label_hour": table[table.SepsisLabel == 1].groupby("patient_id").hour.min()})
        info.index.name = "patient_id"
        blocks = partition(first.index.to_numpy(), hospital)
        block_of = {p: f"{hospital}{k}" for k, part in blocks.items() for p in part}
        info.insert(0, "block", pd.Series(block_of).reindex(info.index))
        info.reset_index().to_csv(out / "patients" / f"{hospital}.csv", index=False)
        summary[hospital] = {"patients_read": report["patients_read"], "rows_read": int(len(table)),
                             "patients_eligible": report["patients_eligible"],
                             "blocks": len(blocks), "block_sizes": [int(len(v)) for v in blocks.values()]}
        for k, part in blocks.items():
            folder = out / "blocks" / f"{hospital}{k}"
            folder.mkdir(parents=True, exist_ok=True)
            epochs[epochs.patient_id.isin(set(part))].to_csv(folder / "epochs.csv", index=False)
            manifest.append({"block": f"{hospital}{k}", "hospital": hospital, "eligible": int(len(part))})
    pd.DataFrame(manifest).to_csv(out / "blocks_manifest.csv", index=False)
    (out / "cohort_summary.json").write_text(json.dumps(
        {"seed": SEED, "target": TARGET, "minimum": MINIMUM, "eligibility": ELIGIBILITY,
         "files_agree_with_manifest": not problems, "hospitals": summary}, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
