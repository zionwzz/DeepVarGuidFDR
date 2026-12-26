"""First stage, score-scale reference and second stage in every rotation of a block, for series of different lengths.

For every split (rotation) of a run of the application workflow (config_run.json, extract.csv and
results/patient_screening.csv written by run_application.py):

    fs      first stage, formed as run_application.screen_split forms it and checked against its stored selection
    ts0     score-scale reference (two_stage.score_scale_pairs) on the first-stage pairs
    stage2  two-stage procedure: the second stage of simulations/second_stage.py (patients of different lengths
            evaluated on their own epochs; level offsets on the unit of a series of median length), group SLOPE at 0.9 q

    python3 -I apply_second_stage.py --run <folder> --tables <folder for the reference tables>

Writes in <run>/second_stage: diagnostics.csv (per split), counts.csv (per split and analysis) and subjects.csv (per
screened patient; patient level, stays in the working folder).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--tables", required=True)
    ap.add_argument("--working-share", type=float, default=0.9)
    a = ap.parse_args()
    os.environ["PREDICTIVE_CACHE"] = str(Path(a.tables).resolve())
    sys.path.insert(0, str(HERE))
    from application import run_application as app
    from simulations import second_stage as rs
    from simulations.calibrated_slope import group_slope, joint_bh_penalties
    from simulations.simulation_base import NormalScoreCalibration, exact_pairs
    from simulations.two_stage import score_scale_pairs

    run = Path(a.run)
    q = float(json.loads((run / "config_run.json").read_text())["q"])
    df = pd.read_csv(run / "extract.csv")
    stored = pd.read_csv(run / "results" / "patient_screening.csv").set_index(["split", "patient_id"])
    diag, counts, subjects = [], [], []

    def parts(patients, rho):
        """(group, v, w) of patients of one length, with their positions in the list."""
        white = [app._whiten(p, rho) for p in patients]
        lengths = np.array([v.size for v, _ in white])
        out = []
        for n in np.unique(lengths):
            idx = np.flatnonzero(lengths == n)
            out.append(({"idx": idx, "n": int(n)}, np.vstack([white[i][0] for i in idx]), np.vstack([white[i][1] for i in idx])))
        return out

    for split in sorted(df.split.unique()):
        d = df[df.split == split]
        cal, test = app._patients(d, "calibration"), app._patients(d, "test")
        m = len(test)
        lam, lam_w = joint_bh_penalties(m, q), joint_bh_penalties(m, a.working_share * q)
        select = lambda pairs, lam: np.linalg.norm(group_slope(pairs, lam), axis=1) > 0
        ids = [p["patient_id"] for p in test]
        ref = stored.loc[[(int(split), i) for i in ids]]

        # first stage and score-scale reference, as run_application.screen_split
        rho = app._rho_from_calibration(cal)
        ns = NormalScoreCalibration([app._whiten(p, rho)[0][None, :] for p in cal])
        def first(p):
            v, w1 = app._whiten(p, rho)
            na, nc, _ = exact_pairs(ns.transform(v)[None, :], w1[None, :])
            return na[0], nc[0]
        fs_c = np.array([first(p) for p in cal]); fs_t = np.array([first(p) for p in test])
        ts0, _ = score_scale_pairs(fs_c, fs_t)

        # the second stage, with its working correlation
        rho2 = rs.s1.rho_from_calibration(cal)
        stage2, ns2_pairs, rdiag = rs.second_stage_pairs(parts(cal, rho2), parts(test, rho2))

        pairs = {"fs": fs_t, "ts0": ts0, "stage2": stage2}
        sel = {"fs": select(fs_t, lam), "ts0": select(ts0, lam), "stage2": select(stage2, lam_w)}
        if not (sel["fs"] == ref.selected_normal_score.to_numpy(bool)).all():
            raise SystemExit(f"split {split}: the stored first-stage selection is not reproduced")
        if not (sel["ts0"] == ref.selected_two_stage.to_numpy(bool)).all():
            raise SystemExit(f"split {split}: the stored two-stage selection is not reproduced")
        lengths = np.array([p["y"].size for p in test])
        table = {"split": int(split), "patient_id": ids, "n_epochs": lengths}
        for k, p in pairs.items():
            table[f"level_{k}"], table[f"scale_{k}"] = p[:, 0], p[:, 1]
            table[f"radius_{k}"], table[f"selected_{k}"] = np.linalg.norm(p, axis=1), sel[k]
            counts.append({"split": int(split), "analysis": k, "m_test": m, "selected": int(sel[k].sum()),
                           "also_first_stage": int((sel[k] & sel["fs"]).sum()),
                           "largest_radius": float(np.linalg.norm(p, axis=1).max()),
                           "lambda_1": float((lam_w if k == "stage2" else lam)[0])})
        subjects.append(pd.DataFrame(table))
        cal_len = np.array([p["y"].size for p in cal])
        diag.append({"split": int(split), "m_test": m, "n_calibration": len(cal), "rho_stage1": float(rho), "rho_stage2": float(rho2),
                     "ns_location": ns.beta, "ns_scale": ns.sigma,
                     "len_median_cal": float(np.median(cal_len)), "len_median_test": float(np.median(lengths)),
                     "lambda_1": float(lam[0]), "lambda_1_working": float(lam_w[0]), **rdiag})
        print(f"split {split}: done (m = {m}, calibration {len(cal)})", flush=True)
    out = run / "second_stage"; out.mkdir(exist_ok=True)
    pd.DataFrame(diag).to_csv(out / "diagnostics.csv", index=False)
    pd.DataFrame(counts).to_csv(out / "counts.csv", index=False)
    pd.concat(subjects, ignore_index=True).to_csv(out / "subjects.csv", index=False)
    print("written:", out, "(the stored first-stage and score-scale selections are reproduced)")


if __name__ == "__main__":
    main()
