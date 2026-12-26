"""The two-stage screen on the level score alone, next to the two-stage screen on the pair (Section 5 of the paper).

In each rotation the two-stage level scores of the screened patients (the level coordinate of the two-stage pair
written by apply_second_stage.py) are given to scalar SLOPE with the two-sided Gaussian critical values of the BH
procedure, Phi^{-1}{1 - 0.9 q j / (2 m)} for j = 1, ..., m, at the working level 0.9 q of the two-stage procedure,
with q = 0.05.  A patient is selected when the fitted coefficient is not zero.  The screen on the pair is group SLOPE
with the chi(2) critical values at the same working level; its stored selection is computed again here and compared.

    python3 -I level_only_screen.py --work <work> --out <work>/level_only

Writes in <out> (aggregates, no patient identifier):
    level_only.json                 numbers selected by each screen and by both; the sepsis label among the patients
                                    selected on the pair and not on the level score alone, and among those selected by
                                    neither screen
    level_only_by_rotation.csv      numbers selected in every rotation

Sepsis: SepsisLabel 1 in at least one hour of the record.  The interval of a proportion is the Clopper-Pearson
interval; the odds ratio is the conditional estimate with its exact 95% interval, stratified by block
(outcome_test.stratified_exact).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "cinc2019"))
from simulations.calibrated_slope import (group_slope, joint_bh_penalties, normal_bh_penalties,   # noqa: E402
                                          slope_prox, slope_support_size)
from outcome_test import exact_interval, stratified_exact                                          # noqa: E402


def load(work):
    """One row per screened patient: block, rotation, two-stage pair, stored selection, sepsis label."""
    manifest = pd.read_csv(work / "blocks_manifest.csv")
    info = pd.concat([pd.read_csv(work / "patients" / f"{h}.csv").assign(hospital=h) for h in ("A", "B")], ignore_index=True)
    rows = [pd.read_csv(work / "blocks" / b / "run" / "second_stage" / "subjects.csv").assign(block=b) for b in manifest.block]
    d = pd.concat(rows, ignore_index=True)
    d = d.merge(info[["patient_id", "block", "hospital", "run_hours", "sepsis_ever"]], on=["patient_id", "block"], how="left",
                validate="one_to_one")
    assert d.sepsis_ever.notna().all() and (d.n_epochs == d.run_hours).all()
    assert not d.duplicated(["block", "patient_id"]).any() and len(d) == int(manifest.eligible.sum())
    return d


def screens(d, q, share):
    """Selection on the pair (group SLOPE) and on the level score alone (scalar SLOPE) in every rotation."""
    pair, level, rows = np.zeros(len(d), bool), np.zeros(len(d), bool), []
    for (block, split), g in d.groupby(["block", "split"], sort=False):
        m, at = len(g), g.index.to_numpy()
        z = g[["level_stage2", "scale_stage2"]].to_numpy(float)
        lam_pair, lam_level = joint_bh_penalties(m, share * q), normal_bh_penalties(m, share * q)
        pair[at] = np.linalg.norm(group_slope(z, lam_pair), axis=1) > 0
        level[at] = slope_prox(z[:, 0], lam_level) != 0
        assert int(level[at].sum()) == slope_support_size(z[:, 0], lam_level), "scalar SLOPE: support size"
        rows.append({"block": block, "rotation": int(split), "screened": m,
                     "first_critical_value_pair": round(float(lam_pair[0]), 4),
                     "first_critical_value_level": round(float(lam_level[0]), 4),
                     "selected_pair": int(pair[at].sum()), "selected_level": int(level[at].sum()),
                     "selected_both": int((pair[at] & level[at]).sum())})
    if not (pair == d.selected_stage2.to_numpy(bool)).all():
        raise SystemExit("the stored two-stage selection is not reproduced")
    return pair, level, pd.DataFrame(rows)


def proportion(g):
    x, n = int(g.sepsis_ever.sum()), int(len(g))
    lo, hi = exact_interval(x, n)
    return {"patients": n, "with_label": x, "percent": round(100.0 * x / n, 1), "interval": [round(100 * lo, 1), round(100 * hi, 1)]}


def exact(d, column):
    """Common odds ratio of the label for the patients of a column against the other patients of d, stratified by block."""
    tables = []
    for _, g in d.groupby("block", sort=False):
        ev, sel = g.sepsis_ever.astype(bool), g[column].astype(bool)
        tables.append((len(g), int(ev.sum()), int(sel.sum()), int((sel & ev).sum())))
    r = stratified_exact(tables)
    return {k: (float(f"{v:.4g}") if isinstance(v, float) else v) for k, v in r.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    work, out = Path(a.work), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((work / "config_run.json").read_text())
    q, share = float(cfg["q"]), float(cfg["working_share"])
    d = load(work)
    d["pair"], d["level"], by_rotation = screens(d, q, share)
    pair_only, neither = d[d.pair & ~d.level], d[~d.pair & ~d.level]
    res = {"q": q, "working_level": round(share * q, 6), "rotations": int(len(by_rotation)), "screened": int(len(d)),
           "first_critical_value": {"pair": [round(float(by_rotation.first_critical_value_pair.min()), 2),
                                             round(float(by_rotation.first_critical_value_pair.max()), 2)],
                                    "level": [round(float(by_rotation.first_critical_value_level.min()), 2),
                                              round(float(by_rotation.first_critical_value_level.max()), 2)]},
           "selected": {"pair": int(d.pair.sum()), "level": int(d.level.sum()), "both": int((d.pair & d.level).sum()),
                        "pair_not_level": int(len(pair_only)), "level_not_pair": int((d.level & ~d.pair).sum()),
                        "neither": int(len(neither))},
           "rotations_with_a_selection": {"pair": int((by_rotation.selected_pair > 0).sum()),
                                          "level": int((by_rotation.selected_level > 0).sum())},
           "label": {"pair_not_level": proportion(pair_only), "neither": proportion(neither)},
           # among the patients that the level-only screen does not select: selected on the pair against the others
           "odds_ratio_pair_not_level_against_neither": exact(d[~d.level], "pair")}
    (out / "level_only.json").write_text(json.dumps(res, indent=2) + "\n")
    by_rotation.to_csv(out / "level_only_by_rotation.csv", index=False)

    s, lab, o = res["selected"], res["label"], res["odds_ratio_pair_not_level_against_neither"]
    print(f"working level {res['working_level']:g}; {res['rotations']} rotations; {res['screened']} screened patients")
    print(f"selected on the pair {s['pair']}, on the level score alone {s['level']}, by both {s['both']}")
    print(f"selected on the pair and not on the level score alone {s['pair_not_level']}: with the label "
          f"{lab['pair_not_level']['with_label']} ({lab['pair_not_level']['percent']}%)")
    print(f"selected by neither {s['neither']}: with the label {lab['neither']['with_label']} ({lab['neither']['percent']}%)")
    print(f"odds ratio {o['odds_ratio']:.2f} ({o['or_lower']:.2f} to {o['or_upper']:.2f}), stratified by block")


if __name__ == "__main__":
    main()
