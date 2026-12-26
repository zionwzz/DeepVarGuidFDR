"""Aggregate summary of the CinC 2019 rotation run (series of different lengths; second stage).

    python3 -I summarise_cinc.py --work <work>

Unit: a screened patient (every eligible patient is screened once).  Sepsis: SepsisLabel 1 in at least one hour of
the file.  Onset after the series: first labelled hour after the last hour of the patient's series (patients
labelled in or before the series are left out of that analysis).  Tests: exact test stratified by block, one-sided,
with the conditional odds ratio and its exact 95% interval (outcome_test.stratified_exact).
Prints aggregates only and writes <work>/summary/summary.json and two aggregate tables.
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
from outcome_test import stratified_exact, exact_interval   # noqa: E402

FLAT_SD = 1.5
KEYS = {"fs": "first stage", "ts0": "score-scale reference", "stage2": "two-stage"}


def kind_of(level, scale):
    by_level = np.abs(level) >= np.abs(scale)
    return np.where(by_level, np.where(level > 0, "level above", "level below"), np.where(scale < 0, "volatility low", "volatility high"))


def load(work):
    manifest = pd.read_csv(work / "blocks_manifest.csv")
    info = pd.concat([pd.read_csv(work / "patients" / f"{h}.csv").assign(hospital=h) for h in ("A", "B")], ignore_index=True)
    rows, diag, r2 = [], [], []
    for block in manifest.block:
        run = work / "blocks" / block / "run"
        s = pd.read_csv(run / "second_stage" / "subjects.csv")
        st = pd.read_csv(run / "results" / "patient_screening.csv")
        s = s.merge(st[["split", "patient_id", "level_estimate", "log_sd_estimate"]], on=["split", "patient_id"], validate="one_to_one")
        e = pd.read_csv(run / "extract.csv").assign(sd_hat=lambda x: np.exp(x.log_sd_hat))
        for (split, role), g in e[e.role.isin(["calibration", "test"])].groupby(["split", "role"]):
            r2.append({"block": block, "split": split, "role": role,
                       "r2": 1 - float(((g.y - g.mu_hat) ** 2).sum() / ((g.y - g.y.mean()) ** 2).sum())})
        w = e[e.role == "test"].groupby(["split", "patient_id"]).agg(window_mean=("y", "mean"), window_sd=("y", "std"),
                                                                     fit_mean=("mu_hat", "mean"), fit_sd_med=("sd_hat", "median")).reset_index()
        s = s.merge(w, on=["split", "patient_id"], validate="one_to_one")
        rows.append(s.assign(block=block))
        diag.append(pd.read_csv(run / "second_stage" / "diagnostics.csv").assign(block=block))
    d = pd.concat(rows, ignore_index=True)
    d = d.merge(info[["patient_id", "hospital", "block", "run_first_hour", "run_hours", "fio2_charted", "sepsis_ever", "first_label_hour"]],
                on=["patient_id", "block"], how="left", validate="one_to_one")
    assert d.sepsis_ever.notna().all() and (d.n_epochs == d.run_hours).all()
    assert not d.duplicated(["block", "patient_id"]).any(), "a patient is screened more than once"
    later = (d.sepsis_ever == 1) & (d.first_label_hour > d.run_first_hour + d.run_hours - 1)
    d["sepsis_after"] = np.where((d.sepsis_ever == 0) | later, later.astype(float), np.nan)
    lo, hi, sd_hi = d.fit_mean.quantile(0.005), d.fit_mean.quantile(0.995), d.fit_sd_med.quantile(0.995)
    d["implausible"] = (d.fit_mean < lo) | (d.fit_mean > hi) | (d.fit_sd_med > sd_hi)
    d["flat"] = d.window_sd <= FLAT_SD
    for k in KEYS:
        d[f"kind_{k}"] = np.where(d[f"selected_{k}"], kind_of(d[f"level_{k}"], d[f"scale_{k}"]), "not selected")
    limits = {"fit_mean_central_99": [float(lo), float(hi)], "fit_sd_99.5": float(sd_hi)}
    return d, pd.concat(diag, ignore_index=True), pd.DataFrame(r2), limits


def test(d, column, label, scope=None):
    x = d.dropna(subset=[label])
    if scope:
        x = x[x.hospital == scope]
    tables = []
    for _, g in x.groupby("block", sort=False):
        ev, sel = g[label].astype(bool), g[column].astype(bool)
        tables.append((len(g), int(ev.sum()), int(sel.sum()), int((sel & ev).sum())))
    r = stratified_exact(tables)
    return {k: (float(f"{v:.4g}") if isinstance(v, float) else v) for k, v in r.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    a = ap.parse_args()
    work = Path(a.work)
    d, diag, r2, limits = load(work)
    out = {"screened": int(len(d)), "blocks": int(d.block.nunique()), "rotations": int(len(diag)), "limits": limits,
           "series_hours": {k: float(v) for k, v in d.run_hours.describe()[["min", "25%", "50%", "75%", "max"]].items()},
           "sepsis_ever": int(d.sepsis_ever.sum()),
           "r2_heldout": [round(float(r2.r2.min()), 3), round(float(r2.r2.median()), 3), round(float(r2.r2.max()), 3)],
           "diagnostics": {k: [round(float(diag[k].min()), 3), round(float(diag[k].median()), 3), round(float(diag[k].max()), 3)]
                           for k in ("rho_stage1", "rho_stage2", "ns_scale", "stage2_tau_a", "stage2_tau_c", "stage2_r", "stage2_final_s_a", "stage2_final_s_c",
                                     "stage2_B_a", "stage2_B_c", "len_median_test")}}
    print(json.dumps({k: v for k, v in out.items()}, indent=1))
    for k, name in KEYS.items():
        sel = d[d[f"selected_{k}"]]
        n_rot = diag.assign(n=d.groupby(["block", "split"])[f"selected_{k}"].sum().reindex(list(zip(diag.block, diag.split))).to_numpy())
        res = {"selected": int(len(sel)), "percent": round(100 * len(sel) / len(d), 2),
               "by_hospital": sel.hospital.value_counts().to_dict(),
               "rotations_with_a_selection": int((n_rot.n > 0).sum()), "max_in_a_rotation": int(n_rot.n.max()),
               "kinds": sel[f"kind_{k}"].value_counts().to_dict(),
               "flat_window": int(sel.flat.sum()), "implausible_baseline": int(sel.implausible.sum()),
               "series_hours_median": float(sel.run_hours.median()) if len(sel) else None,
               "fio2_charted": int(sel.fio2_charted.sum()),
               "sepsis": test(d, f"selected_{k}", "sepsis_ever"),
               "sepsis_A": test(d, f"selected_{k}", "sepsis_ever", "A"), "sepsis_B": test(d, f"selected_{k}", "sepsis_ever", "B"),
               "sepsis_after_series": test(d, f"selected_{k}", "sepsis_after"),
               "sepsis_plausible_baseline_only": test(d[~(d.implausible & d[f"selected_{k}"])], f"selected_{k}", "sepsis_ever")}
        by_kind = []
        for kd, g in d.groupby(f"kind_{k}"):
            x, n = int(g.sepsis_ever.sum()), len(g)
            lo, hi = exact_interval(x, n)
            by_kind.append({"kind": kd, "patients": n, "sepsis": x, "percent": round(100 * x / n, 1), "ci": [round(100 * lo, 1), round(100 * hi, 1)],
                            "flat": int(g.flat.sum()), "fio2_charted": int(g.fio2_charted.sum())})
        res["by_kind"] = by_kind
        out[k] = res
        print(f"\n===== {name}: {res['selected']} of {len(d)} ({res['percent']}%), A/B {res['by_hospital']}, "
              f"rotations with a selection {res['rotations_with_a_selection']} of {len(diag)}, max {res['max_in_a_rotation']}")
        print("  kinds", res["kinds"], "| flat", res["flat_window"], "| implausible baseline", res["implausible_baseline"],
              "| median hours", res["series_hours_median"], "| FiO2 charted", res["fio2_charted"])
        for key in ("sepsis", "sepsis_A", "sepsis_B", "sepsis_after_series", "sepsis_plausible_baseline_only"):
            r = res[key]
            print(f"  {key}: {r['selected_with_event']}/{r['selected']} vs {r['others_with_event']}/{r['others']}; "
                  f"OR {r['odds_ratio']:.2f} ({r['or_lower']:.2f} to {r['or_upper']:.2f}); one-sided p {r['p_one_sided']:.2g}; expected {r['expected_under_null']:.1f}")
        print("  by kind:", pd.DataFrame(by_kind).to_string(index=False).replace("\n", "\n    "))
    ov = {"stage2_in_first_stage": int((d.selected_stage2 & d.selected_fs).sum()), "stage2_in_score_scale": int((d.selected_stage2 & d.selected_ts0).sum()),
          "score_scale_in_first_stage": int((d.selected_ts0 & d.selected_fs).sum())}
    out["overlap"] = ov
    print("\noverlap", ov)
    summary = work / "summary"; summary.mkdir(exist_ok=True)
    (summary / "summary.json").write_text(json.dumps(out, indent=2, default=str))
    # aggregate tables (no identifiers)
    tab = (d.groupby(["hospital", "block"]).agg(screened=("patient_id", "size"), sepsis=("sepsis_ever", "sum"),
                                                first_stage=("selected_fs", "sum"), score_scale=("selected_ts0", "sum"),
                                                two_stage=("selected_stage2", "sum")).reset_index())
    tab.to_csv(summary / "counts_by_block.csv", index=False)
    print(tab.to_string(index=False))


if __name__ == "__main__":
    main()
