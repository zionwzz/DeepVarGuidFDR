"""Summary of the matched simulation (matched_sim.py) next to the CinC application.

    python3 -I summarise_matched.py <matched folder> <work folder of the application>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

folder, work = Path(sys.argv[1]), Path(sys.argv[2])
d = pd.read_csv(folder / "replicates.csv")
app = json.loads((work / "summary" / "summary.json").read_text())
rot = pd.read_csv(folder / "rotations.csv")
law = json.loads((folder / "matched_law.json").read_text())
bins = [12, 18, 24, 48]
out = {"application": {"rotations": int(len(rot)), "stage2_selected": app["stage2"]["selected"],
                       "stage2_per_rotation": app["stage2"]["selected"] / len(rot),
                       "score_scale_selected": app["ts0"]["selected"], "first_stage_share": app["fs"]["percent"] / 100,
                       "fitted_law_median": {k: float(rot[k].median()) for k in ("stage2_tau_a", "stage2_tau_c", "stage2_r")}},
       "laws": {k: {kk: v[kk] for kk in ("tau_a", "tau_c", "r")} for k, v in law.items() if isinstance(v, dict)}, "cells": {}}
for cell, g in d.groupby("cell", sort=False):
    n = len(g)
    res = {"replicates": n, "fitted_law_median": {k: float(g[k].median()) for k in ("stage2_tau_a", "stage2_tau_c", "stage2_r")},
           "first_stage_share": float((g.fs_R / g.m).mean())}
    for a in ("fs", "ts0", "stage2", "stage2_q"):
        fdp = g[f"{a}_fdp"]
        any_false = (g[f"{a}_V"] > 0)
        r = {"selected_per_cohort": float(g[f"{a}_R"].mean()), "false_per_cohort": float(g[f"{a}_V"].mean()),
             "fdr": float(fdp.mean()), "fdr_se": float(fdp.std(ddof=1) / np.sqrt(n)),
             "any_false": float(any_false.mean()), "any_false_se": float(np.sqrt(any_false.mean() * (1 - any_false.mean()) / n)),
             "false_by_length": {f"{lo}+": int(g[f"{a}_V_len{lo}"].sum()) for lo in bins}}
        if g.level_atypical.sum() > 0:
            r["power_level"] = float(g[f"{a}_level_found"].sum() / g.level_atypical.sum())
            r["power_volatility"] = float(g[f"{a}_vol_found"].sum() / g.vol_atypical.sum())
        res[a] = r
    res["screened_by_length"] = {f"{lo}+": int(g[f"screened_len{lo}"].sum()) for lo in bins}
    out["cells"][cell] = res
(folder / "summary_matched.json").write_text(json.dumps(out, indent=1))

print("application: two-stage %d selections in %d rotations (%.2f per rotation); score-scale reference %d; first stage %.1f%%" % (
    out["application"]["stage2_selected"], len(rot), out["application"]["stage2_per_rotation"], app["ts0"]["selected"], 100 * out["application"]["first_stage_share"]))
print("application fitted law (median):", {k: round(v, 3) for k, v in out["application"]["fitted_law_median"].items()})
for cell, r in out["cells"].items():
    print(f"\n== {cell}: {r['replicates']} cohorts; first stage {100 * r['first_stage_share']:.1f}%; fitted law (median) "
          + str({k: round(v, 3) for k, v in r['fitted_law_median'].items()}))
    for a in ("fs", "ts0", "stage2", "stage2_q"):
        x = r[a]
        extra = f"; power level {100 * x['power_level']:.1f}%, volatility {100 * x['power_volatility']:.1f}%" if "power_level" in x else ""
        print(f"  {a:6s} selected/cohort {x['selected_per_cohort']:.3f}, false/cohort {x['false_per_cohort']:.3f}; FDR {100 * x['fdr']:.2f}% ({100 * x['fdr_se']:.2f}); "
              f"any false {100 * x['any_false']:.2f}% ({100 * x['any_false_se']:.2f}){extra}; false by length {x['false_by_length']}")
    print("  screened by length", r["screened_by_length"])
