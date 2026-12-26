"""Inputs of the simulation at the dimensions of the application (matched_sim.py), from the working folder of the
application (after run_block.sh has been run for every block).

    python3 -I matched_inputs.py --work <working folder of the application> --out <matched folder>

Writes in <matched folder>
    rotations.csv          one row per rotation: screened and calibration patients, working correlation of the first
                           and of the second stage, standard deviations and correlation of the fitted law of offsets
    phis.npy               working correlations of the second stage (the AR(1) coefficients of the simulated cohorts)
    lengths.npy            series lengths of the screened patients (patient level; stays in the working folder)
    pool_resp_current.npy  residual pool: calibration patients of the first rotation of every block; standardised
                           residuals whitened with the working correlation of the second stage, first epoch left out,
                           centred at the patient's median and divided by its normalised median absolute deviation
                           (patient level; stays in the working folder)
    data_summaries.json    robust summaries of the screened series to which match_law.py matches the law of offsets
    series_length_counts.csv   number of series of each length (aggregate)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
MAD_TO_SD = 1.4826


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(HERE))
    from application import run_application as app
    from simulations import second_stage as rs
    work, out = Path(a.work), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    blocks = sorted(p.name for p in (work / "blocks").iterdir())
    rotations, pool, means, sds = [], [], [], []
    for block in blocks:
        run = work / "blocks" / block / "run"
        diag = pd.read_csv(run / "second_stage" / "diagnostics.csv")
        rotations.append(diag[["split", "m_test", "n_calibration", "rho_stage1", "rho_stage2", "stage2_tau_a", "stage2_tau_c", "stage2_r"]].assign(block=block))
        df = pd.read_csv(run / "extract.csv")
        first = df[df.split == df.split.min()]
        rho = float(diag.loc[diag.split == df.split.min(), "rho_stage2"].iloc[0])
        cal = app._patients(first, "calibration")
        assert abs(rs.s1.rho_from_calibration(cal) - rho) < 1e-12
        for p in cal:
            z = (p["y"] - p["mu"]) / p["sd"]
            v = (z[1:] - rho * z[:-1]) / np.sqrt(1 - rho * rho)
            centred = v - np.median(v)
            spread = MAD_TO_SD * np.median(np.abs(centred))
            if spread > 0:
                pool.append(centred / spread)
        test = df[df.role == "test"]
        z = (test.y - test.mu_hat) / np.exp(test.log_sd_hat)
        g = z.groupby([test.split, test.patient_id], sort=False)
        means.append(g.mean().to_numpy()); sds.append(g.std(ddof=1).to_numpy())
    rot = pd.concat(rotations, ignore_index=True)[["block", "split", "m_test", "n_calibration", "rho_stage1", "rho_stage2", "stage2_tau_a", "stage2_tau_c", "stage2_r"]]
    rot.to_csv(out / "rotations.csv", index=False)
    np.save(out / "phis.npy", rot.rho_stage2.to_numpy())
    np.save(out / "pool_resp_current.npy", np.concatenate(pool))
    info = pd.concat([pd.read_csv(work / "patients" / f"{h}.csv") for h in ("A", "B")], ignore_index=True)
    lengths = info.loc[info.run_hours.notna(), "run_hours"].astype(int).to_numpy()
    np.save(out / "lengths.npy", lengths)
    values, counts = np.unique(lengths, return_counts=True)
    pd.DataFrame({"hours": values, "series": counts}).to_csv(out / "series_length_counts.csv", index=False)
    mean, sd = np.concatenate(means), np.concatenate(sds)
    keep = sd > 0
    ms = float(np.median(sd[keep]))
    u, v = mean[keep] / ms, np.log(sd[keep] / ms)
    rsd = lambda x: MAD_TO_SD * float(np.median(np.abs(x - np.median(x))))
    iqr = lambda x: float(np.subtract(*np.quantile(x, [0.75, 0.25])))
    summary = {"patients": int(keep.sum()), "median_sd_z": ms, "robust_sd_mean": rsd(u), "robust_sd_logsd": rsd(v),
               "spearman_mean_logsd": float(stats.spearmanr(u, v)[0]), "iqr_mean": iqr(u), "iqr_logsd": iqr(v),
               "zero_sd_patients_dropped": int((~keep).sum())}
    (out / "data_summaries.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    print("rotations", len(rot), "| pool", sum(len(x) for x in pool), "| series", len(lengths))


if __name__ == "__main__":
    main()
