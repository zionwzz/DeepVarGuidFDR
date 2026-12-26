"""Tables and numbers of the study with series of 12 and 24 epochs (Supplementary Section S5.5).

Reads the per-configuration summary of the study (configurations.csv: one row per configuration and analysis) and the
replication of the configurations with the largest estimates (replication.csv), and writes

    numbers.json            every number quoted in the text
    tab_ss_null.tex         configurations without nonnull patients: probability of any selection
    tab_ss_nonnull.tex      configurations with nonnull patients: FDR and departures found

Analyses in the files: fs first stage; ns score-scale reference; f2 first-stage pair formed with the calibration
constants and the working correlation of the second stage; ts two-stage procedure (working level 0.9 q); tsq the
same pairs at the level q.

    python3 report_short_series.py --results <folder with configurations.csv> --out <folder>
"""
import argparse
import json
from pathlib import Path

import pandas as pd

NULL = [("hom_null", "none"), ("volhet_weak_null", "(0, 0.12)"), ("het_weak_null", "(0.30, 0.10)"), ("het_mod_null", "(0.75, 0.25)"),
        ("het_strong_null", "(1.25, 0.40)"), ("volhet_null", "(0, 0.40)"), ("corr_null", "(1.25, 0.40), $-0.4$")]
ALT = [("hom_sparse", "none", "10\\%, five standard errors"), ("het_mod_out", "(0.75, 0.25)", "5\\%"),
       ("het_strong_out", "(1.25, 0.40)", "5\\%"), ("corr_out", "(1.25, 0.40), $-0.4$", "5\\%")]
LAWS = [("gauss", "Gaussian"), ("t5", "$t_5$"), ("pool_resp", "Respiratory rate"), ("pool_o2sat", "Oxygen saturation")]
EPOCHS = {"epochs24": 24, "epochs12": 12}


def rnd(x, k=1):
    return float(f"{x:.{k}f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res, out = Path(a.results), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(res / "configurations.csv")
    d["pct"], d["se_pct"], d["epochs"] = 100 * d.quantity, 100 * d.se, d.geometry.map(EPOCHS)
    rep = pd.read_csv(res / "replication.csv")
    null_names, alt_names = [s for s, _ in NULL], [s for s, _, _ in ALT]
    get = lambda scenario, analysis: d[(d.scenario == scenario) & (d.analysis == analysis)]
    cell = lambda scenario, epochs, law, analysis: d[(d.scenario == scenario) & (d.epochs == epochs) & (d.law == law) & (d.analysis == analysis)].iloc[0]

    numbers = {"configurations": int(d[d.analysis == "ts"].shape[0]),
               "cohorts": int(d[d.analysis == "ts"].replicates.sum()),
               "null_configurations": int(d[(d.analysis == "ts") & d.scenario.isin(null_names)].shape[0])}
    for key, name in (("two_stage", "ts"), ("two_stage_at_q", "tsq"), ("score_scale", "ns")):
        x = d[(d.analysis == name) & d.scenario.isin(null_names)]
        by = x.groupby("scenario").pct.mean()
        numbers[key + "_null"] = {"mean": rnd(x.pct.mean()), "largest": rnd(x.pct.max()), "above_5": int((x.pct > 5.0).sum()),
                                  "exceeding": int((x.pct - 2 * x.se_pct > 5.0).sum()),
                                  "scenario_means": [rnd(by.min()), rnd(by.max())]}
        y = d[(d.analysis == name) & d.scenario.isin(alt_names)]
        numbers[key + "_fdr"] = {"range": [rnd(y.pct.min()), rnd(y.pct.max())], "exceeding": int((y.pct - 2 * y.se_pct > 5.0).sum()),
                                 "scenario_means": [rnd(y.groupby("scenario").pct.mean().min()), rnd(y.groupby("scenario").pct.mean().max())]}
    numbers["score_scale_null"]["volatility_only"] = [rnd(get("volhet_null", "ns").pct.min()), rnd(get("volhet_null", "ns").pct.max())]
    for name, key in (("fs", "first_stage"), ("f2", "first_stage_pair_with_second_stage_constants")):
        x = get("hom_null", name)
        numbers[key + "_no_offsets"] = {"mean": rnd(x.pct.mean()), "largest": rnd(x.pct.max()),
                                        "epochs_24": [rnd(x[x.epochs == 24].pct.min()), rnd(x[x.epochs == 24].pct.max())],
                                        "epochs_12": [rnd(x[x.epochs == 12].pct.min()), rnd(x[x.epochs == 12].pct.max())],
                                        "exceeding": int((x.pct - 2 * x.se_pct > 5.0).sum())}
    power = {}
    for scenario in alt_names:
        for name in ("fs", "ns", "ts"):
            x = get(scenario, name)
            power[f"{scenario}:{name}"] = {"level": [rnd(100 * x.level_power.min(), 0), rnd(100 * x.level_power.max(), 0)],
                                           "volatility": [rnd(100 * x.vol_power.min(), 0), rnd(100 * x.vol_power.max(), 0)]}
    differ = d[d.scenario.isin(["het_mod_out", "het_strong_out", "corr_out"])]
    for name in ("ns", "ts"):
        x = differ[differ.analysis == name]
        power[f"typical_patients_differ:{name}"] = {"level": [rnd(100 * x.level_power.min(), 0), rnd(100 * x.level_power.max(), 0)],
                                                    "volatility": [rnd(100 * x.vol_power.min(), 0), rnd(100 * x.vol_power.max(), 0)]}
    numbers["departures_found"] = power
    numbers["replication"] = {"configurations": int(rep.cell.nunique()), "cohorts_each": int(rep.replicates.iloc[0]),
                              "two_stage": [rnd(100 * rep[rep.analysis == "ts"].quantity.min()), rnd(100 * rep[rep.analysis == "ts"].quantity.max())],
                              "two_stage_at_q": [rnd(100 * rep[rep.analysis == "tsq"].quantity.min()), rnd(100 * rep[rep.analysis == "tsq"].quantity.max())]}
    (out / "numbers.json").write_text(json.dumps(numbers, indent=1))

    rows = []
    for scenario, label in NULL:
        for epochs in (24, 12):
            cells = [f"{cell(scenario, epochs, law, name).pct:.1f}" for name in ("ns", "tsq", "ts") for law, _ in LAWS]
            rows.append(f"{label} & {epochs} & " + " & ".join(cells) + " \\\\")
    (out / "tab_ss_null.tex").write_text("\n".join(rows) + "\n")
    rows = []
    for scenario, label, share in ALT:
        for epochs in (24, 12):
            for law, law_label in LAWS:
                ns, rq, ts = (cell(scenario, epochs, law, name) for name in ("ns", "tsq", "ts"))
                rows.append(f"{label} & {epochs} & {law_label} & {ns.pct:.1f} ({ns.se_pct:.1f}) & {100 * ns.level_power:.0f} & {100 * ns.vol_power:.0f} & "
                            f"{rq.pct:.1f} & {ts.pct:.1f} ({ts.se_pct:.1f}) & {100 * ts.level_power:.0f} & {100 * ts.vol_power:.0f} \\\\")
        rows.append("\\addlinespace")
    (out / "tab_ss_nonnull.tex").write_text("\n".join(rows[:-1]) + "\n")
    print(json.dumps(numbers, indent=1))


if __name__ == "__main__":
    main()
