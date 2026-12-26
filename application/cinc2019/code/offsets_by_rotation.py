"""Fitted law of the offsets of typical patients, and estimated offsets, by rotation (application; reads no label).

For every rotation of every block the second stage is formed once more with its details kept, and the following are
written: the spread of the fitted law of offsets in the units of the response (level) and of the log standard
deviation, its correlation, the constants of the final standardisation, and, per screened patient, the estimated
offsets (roots of the two pivots).  The selections are recomputed and must equal those stored by
apply_second_stage.py.

    python3 -I offsets_by_rotation.py --work <work> --tables <tables> [--rho-tables <npz>]

Writes <work>/summary/law_by_rotation.csv (aggregate) and <work>/patient_level/offsets.csv (patient level; stays
in the working folder).
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--tables", required=True)
    ap.add_argument("--rho-tables")
    ap.add_argument("--working-share", type=float, default=0.9)
    a = ap.parse_args()
    os.environ["PREDICTIVE_CACHE"] = str(Path(a.tables).resolve())
    sys.path.insert(0, str(HERE))
    from application import run_application as app
    from simulations import second_stage as rs
    from simulations.calibrated_slope import group_slope, joint_bh_penalties
    rp, pr, s1 = rs.rp, rs.pr, rs.s1
    if a.rho_tables:                                              # deterministic per length; identical to recomputing
        z = np.load(a.rho_tables)
        s1._RHO_TABLES.update({int(n): z[n] for n in z.files})
    work = Path(a.work)
    blocks = pd.read_csv(work / "blocks_manifest.csv").block.tolist()
    laws, patients = [], []
    for block in blocks:
        run = work / "blocks" / block / "run"
        df = pd.read_csv(run / "extract.csv")
        stored = pd.read_csv(run / "second_stage" / "subjects.csv").set_index(["split", "patient_id"])
        for split in sorted(df.split.unique()):
            d = df[df.split == split]
            cal, test = app._patients(d, "calibration"), app._patients(d, "test")
            rho = s1.rho_from_calibration(cal)

            def parts(pats):
                white = [app._whiten(p, rho) for p in pats]
                n = np.array([v.size for v, _ in white])
                return [({"idx": np.flatnonzero(n == L), "n": int(L)}, np.vstack([white[i][0] for i in np.flatnonzero(n == L)]),
                         np.vstack([white[i][1] for i in np.flatnonzero(n == L)])) for L in np.unique(n)]
            cp, tp = parts(cal), parts(test)
            width = max(max(v.shape[1] for _, v, _ in cp), max(v.shape[1] for _, v, _ in tp))
            Vc, Wc, nc = rs.pad(cp, width)
            Vt, Wt, nt = rs.pad(tp, width)
            ns = s1.ShrunkenCalibration([Vc[i, :nc[i]] for i in range(len(Vc))])
            lengths = np.r_[nc, nt]
            pv = rs.PaddedPivot(ns, lengths)
            unit = np.sqrt(np.median(lengths) / lengths)
            rc, rt, info = rp.rosenblatt_pairs(Vc, Wc, Vt, Wt, ns, rs.fit_reference, rs.padded_exact_pairs, pv=pv, details=True, unit=unit)
            final, refs = pr.final_pairs_predictive(rc, rt, rs.fit_reference)
            m = len(test)
            lam_w = joint_bh_penalties(m, a.working_share * 0.05)
            sel = np.linalg.norm(group_slope(final, lam_w), axis=1) > 0
            ids = [p["patient_id"] for p in test]
            ref = stored.loc[[(int(split), i) for i in ids]]
            if not (sel == ref.selected_stage2.to_numpy(bool)).all() or not np.allclose(final[:, 0], ref.level_stage2.to_numpy(float)):
                raise SystemExit(f"{block} rotation {split}: the stored two-stage pairs are not reproduced")
            n_cal = len(cal)
            norm_w = np.linalg.norm(np.vstack([Wc, Wt]), axis=1)
            to_response = ns.sigma / (info["rho_a"] * unit * norm_w)        # linear level score -> units of the response
            p = info["prelim"]
            fa, fc = refs["fits"]
            laws.append({"block": block, "split": int(split), "m_test": m, "n_calibration": n_cal, "reference_patients": int(len(lengths)),
                         "rho_second_stage": float(rho), "sigma": float(ns.sigma), "B_location": ns.report["B_a"], "B_scale": ns.report["B_c"],
                         "k_c": info["k_c"], "rho_a": info["rho_a"],
                         "level_spread_found": bool(p["a"]["integrated"]), "log_sd_spread_found": bool(p["c"]["integrated"]),
                         "tau_level_linear": p["a"]["tau"], "tau_level_response_units": p["a"]["tau"] * float(np.median(to_response)),
                         "tau_log_sd": p["c"]["tau"] / info["k_c"], "tau_log_sd_upper": p["c"]["tau_mix"] / info["k_c"],
                         "mu_level_response_units": p["a"]["mu"] * float(np.median(to_response)), "mu_log_sd": p["c"]["mu"] / info["k_c"],
                         "correlation": p["a"].get("r", 0.0),
                         "final_mu_level": fa["mu"], "final_s_level": fa["s"], "final_beta": fa.get("beta", float("nan")),
                         "final_mu_volatility": fc["mu"], "final_s_volatility": fc["s"],
                         "updates_level": fa.get("updates", np.nan), "updates_volatility": fc.get("updates", np.nan)})
            level_units = info["linear"][:, 0] * to_response                # estimated level offset, units of the response
            patients.append(pd.DataFrame({"block": block, "split": int(split), "patient_id": ids, "n_epochs": nt,
                                          "level_offset": level_units[n_cal:], "log_sd_offset": info["c"][n_cal:],
                                          "level_linear": info["linear"][n_cal:, 0], "volatility_linear": info["linear"][n_cal:, 1],
                                          "selected_stage2": sel}))
        print(block, "done", flush=True)
    (work / "summary").mkdir(exist_ok=True)
    (work / "patient_level").mkdir(exist_ok=True)
    pd.DataFrame(laws).to_csv(work / "summary" / "law_by_rotation.csv", index=False)
    pd.concat(patients, ignore_index=True).to_csv(work / "patient_level" / "offsets.csv", index=False)
    L = pd.DataFrame(laws)
    print(L[["tau_level_response_units", "tau_log_sd", "tau_log_sd_upper", "correlation", "B_location", "B_scale", "final_s_level", "final_s_volatility"]].describe().round(3).to_string())
    print("level spread found in", int(L.level_spread_found.sum()), "of", len(L), "; log-SD spread in", int(L.log_sd_spread_found.sum()))


if __name__ == "__main__":
    main()
