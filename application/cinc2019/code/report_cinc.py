"""Numbers, tables and figures of the CinC 2019 application over all blocks (rotation design, series of unequal length).

Reads the files written by run_application.py and apply_second_stage.py for every block, law_by_rotation.csv and
the patient files of build_cinc_mixed.py (which hold the sepsis label).  Unit: a screened patient; every
eligible patient is screened once.

    python3 -I report_cinc.py --work <work> --out <work>/report

Writes in <out>:
    numbers.json                 every number quoted in the paper and the supplement
    tab_cinc_blocks.tex          the application by block
    tab_cinc_outcome.tex         screened and selected patients with the sepsis label, by block
    tab_cinc_kinds.tex           kinds of selection, first stage and two-stage, with the sepsis label
    tab_cinc_lengths.tex         selection by length of the series
    tab_cinc_rank.tex            sepsis label among the patients ranked highest by the scores
    counts_by_block.csv, counts_by_rotation.csv   (no identifiers)
    figures/cinc_patient_maps_counts                          main paper, Figure 5 (a)-(c): scores of both analyses with the
                                                              numbers selected by kind; label among the highest-ranked
    figures/cinc_trajectories_defg                            main paper, Figure 5 (d)-(g): series of four patients
    figures/cinc_trajectories                                 the same four series as a figure of its own (README figures)
    figures/cinc_calibration_qq, cinc_residual_dependence, cinc_population_fit, cinc_patient_reference
                                                              diagnostics of Supplementary Section S7
    patient_level/trajectory_patients.csv        the patients shown (stays in the working folder)

Sepsis: SepsisLabel 1 in at least one hour of the record.  Tests: conditional estimate of the common odds ratio
with its exact 95% interval and an exact one-sided test, stratified by block (outcome_test.stratified_exact).
Ranking (function ranking): in each rotation the patients are ranked by the absolute level score or by the radius of
the pair, of the first stage or of the two-stage analysis, and the k highest are taken; the patients are those whose
series ends within the first 48 (or 60) hours of the record, because first-stage scores increase with the length of a
series and records with the label are the long ones.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "application"))
sys.path.insert(0, str(HERE / "cinc2019"))
import make_figures as mf                                   # noqa: E402  (style, colours and helpers of the paper's figures)
from outcome_test import exact_interval, stratified_exact  # noqa: E402

import matplotlib.pyplot as plt          # noqa: E402
from matplotlib.lines import Line2D      # noqa: E402
from matplotlib.patches import Circle, Rectangle, Wedge  # noqa: E402
from matplotlib.transforms import Bbox   # noqa: E402
from matplotlib.ticker import MaxNLocator
from scipy import stats                  # noqa: E402

FLAT_SD = 1.5            # breaths per minute: a series with a standard deviation of at most this is called flat
C, INK, INK2, MUTED, GRID, AXIS, FAINT = mf.COLOR, mf.INK, mf.INK2, mf.MUTED, mf.GRID, mf.AXIS, mf.FAINT
RING = "#ecebe6"
BOUNDARY_LABEL = "Selection boundary; between the circles it depends on the rotation"
ANALYSES = {"fs": "first stage", "ts": "two-stage", "ss": "score-scale reference"}
SEL = {"fs": "selected_fs", "ts": "selected_stage2", "ss": "selected_ts0"}
PAIR = {"fs": ("level_fs", "scale_fs"), "ts": ("level_stage2", "scale_stage2"), "ss": ("level_ts0", "scale_ts0")}
KIND_ORDER = ["level above", "volatility low", "volatility high", "level below"]
KIND_NAME = {"level above": "Level above the baseline", "volatility low": "Volatility too low",
             "volatility high": "Volatility too high", "level below": "Level below the baseline", "not selected": "Not selected"}
KIND_SHORT = {"level above": "Level above", "volatility low": "Volatility too low", "volatility high": "Volatility too high",
              "level below": "Level below"}
LENGTH_BINS = [(12, 17), (18, 23), (24, 47), (48, 10_000)]
LENGTH_NAME = ["12 to 17", "18 to 23", "24 to 47", "48 or more"]
RANK_K = 50                     # the k highest patients of a rotation are taken, k = 1, ..., RANK_K
RANK_HOURS = (48, 60)           # patients whose series ends within the first so many hours of the record; the first is drawn
RANK_SHOWN = (1, 3, 5, 10, 20, 50)
RANK_NAME = {"level_fs": "First stage, level score", "radius_fs": "First stage, radius",
             "level_ts": "Two-stage, level score", "radius_ts": "Two-stage, radius"}
RANK_DIFFERENCES = (("radius_ts", "radius_fs"), ("level_ts", "level_fs"), ("radius_fs", "level_fs"), ("radius_ts", "level_ts"))
RANK_SEED, RANK_SAMPLES = 20261211, 5000


def kind_of(level, scale):
    by_level = np.abs(level) >= np.abs(scale)
    return np.where(by_level, np.where(level > 0, "level above", "level below"), np.where(scale < 0, "volatility low", "volatility high"))


def rng(values, digits=2):
    values = np.asarray(values, float)
    return [round(float(values.min()), digits), round(float(values.max()), digits)]


def pct(x, n, digits=1):
    return round(100.0 * x / n, digits)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load(work):
    manifest = pd.read_csv(work / "blocks_manifest.csv")[["block", "hospital", "eligible"]]
    manifest["number"] = manifest.block.str[1:].astype(int)
    manifest = manifest.sort_values(["hospital", "number"]).reset_index(drop=True)
    info = pd.concat([pd.read_csv(work / "patients" / f"{h}.csv").assign(hospital=h) for h in ("A", "B")], ignore_index=True)
    law = pd.read_csv(work / "summary" / "law_by_rotation.csv")
    offsets = pd.read_csv(work / "patient_level" / "offsets.csv")
    screen, held, quant, diag = [], [], [], []
    for block, hospital in zip(manifest.block, manifest.hospital):
        run = work / "blocks" / block / "run"
        s = pd.read_csv(run / "second_stage" / "subjects.csv")
        st = pd.read_csv(run / "results" / "patient_screening.csv")
        s = s.merge(st[["split", "patient_id", "level_estimate", "log_sd_estimate", "selected_analytic", "selected_tolerance"]],
                    on=["split", "patient_id"], validate="one_to_one")
        screen.append(s.assign(block=block))
        quant.append(pd.read_csv(run / "results" / "calibration_quantiles.csv").assign(block=block))
        ext = pd.read_csv(run / "extract.csv")
        sizes = ext.drop_duplicates(["split", "patient_id"]).groupby(["split", "role"]).size().unstack()
        ext = ext[ext.role.isin(["calibration", "test"])].assign(block=block)
        held.append(ext)
        this = json.loads((run / "results" / "split_diagnostics.json").read_text())
        for d in this["splits"]:
            g = ext[ext.split == d["split"]]
            r2 = 1.0 - float(((g.y - g.mu_hat) ** 2).sum() / ((g.y - g.y.mean()) ** 2).sum())
            cal_len = g[g.role == "calibration"].groupby("patient_id").size().to_numpy()
            diag.append({"block": block, "hospital": hospital, **{k: v for k, v in d.items() if not k.startswith("ref_")},
                         "heldout_r2": r2, "n_train": int(sizes.loc[d["split"], "train"]), "calibration_lengths": cal_len})
    screen, held = pd.concat(screen, ignore_index=True), pd.concat(held, ignore_index=True)
    test = held[held.role == "test"].assign(sd_hat=lambda d: np.exp(d.log_sd_hat))
    window = test.groupby(["block", "patient_id"]).agg(window_mean=("y", "mean"), window_sd=("y", "std"), fitted_mean=("mu_hat", "mean"),
                                                       fitted_sd=("sd_hat", "median")).reset_index()
    screen = screen.merge(window, on=["block", "patient_id"], validate="one_to_one")
    screen = screen.merge(info[["patient_id", "hospital", "block", "n_hours", "run_first_hour", "run_hours", "fio2_charted", "sepsis_ever",
                                "first_label_hour"]], on=["patient_id", "block"], how="left", validate="one_to_one")
    screen = screen.merge(offsets[["block", "patient_id", "level_offset", "log_sd_offset"]], on=["block", "patient_id"], validate="one_to_one")
    assert screen.sepsis_ever.notna().all() and (screen.n_epochs == screen.run_hours).all()
    assert not screen.duplicated(["block", "patient_id"]).any() and len(screen) == int(manifest.eligible.sum())
    later = (screen.sepsis_ever == 1) & (screen.first_label_hour > screen.run_first_hour + screen.run_hours - 1)
    screen["sepsis_after"] = np.where((screen.sepsis_ever == 0) | later, later.astype(float), np.nan)
    lo, hi, sd_hi = screen.fitted_mean.quantile(0.005), screen.fitted_mean.quantile(0.995), screen.fitted_sd.quantile(0.995)
    screen["baseline_implausible"] = (screen.fitted_mean < lo) | (screen.fitted_mean > hi) | (screen.fitted_sd > sd_hi)
    screen["flat"] = screen.window_sd <= FLAT_SD
    for a in ANALYSES:
        screen[f"kind_{a}"] = np.where(screen[SEL[a]], kind_of(screen[PAIR[a][0]], screen[PAIR[a][1]]), "not selected")
        screen[f"radius_{a}"] = np.hypot(screen[PAIR[a][0]], screen[PAIR[a][1]])
    screen["length_group"] = pd.cut(screen.run_hours, [b[0] - 1 for b in LENGTH_BINS] + [10_000], labels=LENGTH_NAME)
    screen["stay_quartile"] = pd.qcut(screen.n_hours, 4, labels=False)
    limits = {"fitted_mean_central_99": [float(lo), float(hi)], "fitted_sd_99_5": float(sd_hi)}
    return {"manifest": manifest, "screen": screen, "held": held, "quant": pd.concat(quant, ignore_index=True),
            "diag": diag, "law": law, "limits": limits, "blocks": list(manifest.block)}


def exact(d, column, label, by=("block",), scope=None):
    x = d.dropna(subset=[label])
    if scope:
        x = x[x.hospital == scope]
    tables = []
    for _, g in x.groupby(list(by), sort=False):
        ev, sel = g[label].astype(bool), g[column].astype(bool)
        tables.append((len(g), int(ev.sum()), int(sel.sum()), int((sel & ev).sum())))
    r = stratified_exact(tables)
    return {k: (float(f"{v:.4g}") if isinstance(v, float) else v) for k, v in r.items()}


def proportion(g, label="sepsis_ever"):
    x, n = int(g[label].sum()), int(g[label].notna().sum())
    lo, hi = exact_interval(x, n) if n else (float("nan"),) * 2
    return {"with_label": x, "patients": n, "percent": pct(x, n) if n else None, "interval": [round(100 * lo, 1), round(100 * hi, 1)]}


# ---------------------------------------------------------------------------
# The sepsis label among the patients ranked highest by the scores
# ---------------------------------------------------------------------------

def rank_value(s, name):
    what, a = name.split("_")
    return np.abs(s[PAIR[a][0]].to_numpy()) if what == "level" else s[f"radius_{a}"].to_numpy()


def ranking(s):
    """In each rotation the patients whose series ends within the first RANK_HOURS hours of the record are ranked by one
    of four statistics (RANK_NAME) and the k highest are taken, k = 1, ..., RANK_K; with_label_among_top gives the number
    of them, over all rotations, who have the sepsis label.  Differences between two rankings are in percentage points of
    the patients taken, with percentile intervals from RANK_SAMPLES samples of the rotations drawn with replacement."""
    rotation = (s.block + "/" + s.split.astype(str)).to_numpy()
    end = (s.run_first_hour + s.run_hours).to_numpy()                 # hours of the record up to the end of the series
    label, chosen = s.sepsis_ever.to_numpy().astype(int), s.selected_stage2.to_numpy(bool)
    value = {name: rank_value(s, name) for name in RANK_NAME}
    k = np.arange(1, RANK_K + 1)
    without, with_label = s[s.sepsis_ever == 0], s[s.sepsis_ever == 1]
    out = {"largest_k": RANK_K, "samples": RANK_SAMPLES, "records": {
        "without_label": int(len(without)), "without_label_hours_99_percent": float(without.n_hours.quantile(0.99)),
        "without_label_longer_than_60_hours": int((without.n_hours > 60).sum()), "with_label_hours_median": float(with_label.n_hours.median()),
        "with_label_percent_by_series_hours": {name: pct(label[(s.run_hours >= lo) & (s.run_hours <= hi)].sum(), ((s.run_hours >= lo) & (s.run_hours <= hi)).sum())
                                               for (lo, hi), name in zip(LENGTH_BINS, LENGTH_NAME)},
        "rank_correlation_of_radius_with_series_hours": {a: round(float(stats.spearmanr(s[f"radius_{a}"], s.run_hours)[0]), 3) for a in ("fs", "ts")}}}
    for index, hours in enumerate(RANK_HOURS):
        keep = end <= hours
        where = [np.flatnonzero(keep & (rotation == r)) for r in np.unique(rotation[keep])]
        n_rot = len(where)
        assert min(len(w) for w in where) >= RANK_K
        selected = np.array([int(chosen[w].sum()) for w in where])
        hits, at = {}, {}
        for name, v in value.items():
            assert len(np.unique(v[keep])) == int(keep.sum())                     # no ties: the order is unique
            order = [w[np.argsort(-v[w], kind="mergesort")] for w in where]
            hits[name] = np.array([np.cumsum(label[o[:RANK_K]]) for o in order], float)
            at[name] = int(sum(label[o[:c]].sum() for o, c in zip(order, selected)))    # as many as the two-stage analysis selects
            if name == "radius_ts":                                               # which, by its radius, are its discoveries
                assert all(chosen[o[:c]].all() for o, c in zip(order, selected))
        draw = np.random.default_rng([RANK_SEED, 0, index]).integers(0, n_rot, size=(RANK_SAMPLES, n_rot))
        times = np.zeros((RANK_SAMPLES, n_rot))
        np.add.at(times, (np.repeat(np.arange(RANK_SAMPLES), n_rot), draw.ravel()), 1.0)       # times each rotation is drawn
        share = {name: 100 * hits[name].sum(0) / (n_rot * k) for name in value}
        boot = {name: 100 * (times @ hits[name]) / (n_rot * k) for name in value}
        res = {"patients": int(keep.sum()), "with_label": int(label[keep].sum()), "percent": pct(label[keep].sum(), keep.sum()),
               "rotations": n_rot, "patients_per_rotation": [int(min(len(w) for w in where)), int(max(len(w) for w in where))],
               "series_hours_quartiles": {name: [float(q) for q in np.quantile(s.run_hours.to_numpy()[keep & (label == value_)], [0.25, 0.5, 0.75])]
                                          for name, value_ in (("with_label", 1), ("without_label", 0))},
               "two_stage_selected": int(selected.sum()), "with_label_among_as_many_as_selected": at,
               "with_label_among_top": {name: [int(v) for v in hits[name].sum(0)] for name in value},
               "percent_among_top": {name: {str(j): round(float(share[name][j - 1]), 1) for j in RANK_SHOWN} for name in value},
               "differences": {}}
        for a, b in RANK_DIFFERENCES:
            d, db = share[a] - share[b], boot[a] - boot[b]
            lo, hi = np.quantile(db, 0.025, axis=0), np.quantile(db, 0.975, axis=0)
            res["differences"][f"{a} minus {b}"] = {
                "larger_for": int((d > 0).sum()), "not_larger_at": [int(j) for j in k[d <= 0]],
                "interval_above_zero_for": int((lo > 0).sum()), "interval_not_above_zero_at": [int(j) for j in k[lo <= 0]],
                "mean_over_k": round(float(d.mean()), 4),
                "mean_over_k_interval": [round(float(np.quantile(db.mean(axis=1), p)), 4) for p in (0.025, 0.975)],
                "at": {str(j): {"difference": round(float(d[j - 1]), 4), "interval": [round(float(lo[j - 1]), 4), round(float(hi[j - 1]), 4)]}
                       for j in RANK_SHOWN}}
        out[str(hours)] = res
    return out


# ---------------------------------------------------------------------------
# Numbers
# ---------------------------------------------------------------------------

def numbers(data, work):
    s, law, diag = data["screen"], data["law"], data["diag"]
    cohort = json.loads((work / "cohort_summary.json").read_text())
    hosp = cohort["hospitals"]
    D = pd.DataFrame([{k: v for k, v in d.items() if not isinstance(v, (list, np.ndarray))} for d in diag])
    out = {"cohort": {
        "analysis_patients": {h: hosp[h]["patients_read"] for h in ("A", "B")},
        "eligible": {h: hosp[h]["patients_eligible"] for h in ("A", "B")}, "eligible_all": int(len(s)),
        "blocks": {h: hosp[h]["blocks"] for h in ("A", "B")}, "block_sizes": rng(data["manifest"].eligible, 0),
        "rotations": int(len(D)), "minimum_hours": cohort["min_hours"],
        "training_per_rotation": rng(D.n_train, 0), "calibration_per_rotation": rng(D.n_calibration, 0), "screened_per_rotation": rng(D.m_test, 0),
        "series_hours": {"min": int(s.run_hours.min()), "q25": float(s.run_hours.quantile(.25)), "median": float(s.run_hours.median()),
                         "q75": float(s.run_hours.quantile(.75)), "max": int(s.run_hours.max()),
                         "below_24": int((s.run_hours < 24).sum()), "at_least_48": int((s.run_hours >= 48).sum())},
        "window_sd_quartiles": [round(float(v), 2) for v in s.window_sd.quantile([.25, .5, .75])],
        "flat_series": int(s.flat.sum()), "fio2_charted_percent": pct(s.fio2_charted.sum(), len(s)),
        "sepsis": {"all": proportion(s), "A": proportion(s[s.hospital == "A"]), "B": proportion(s[s.hospital == "B"])}}}
    acf_b = np.array([d["acf_standardised_residuals"] for d in diag], float)
    acf_a = np.array([d["acf_whitened_residuals"] for d in diag], float)
    out["diagnostics"] = {
        "working_correlation": rng(D.rho_hat), "working_correlation_second_stage": rng(law.rho_second_stage),
        "heldout_r2": rng(D.heldout_r2), "heldout_r2_median": round(float(D.heldout_r2.median()), 2),
        "normal_score_sd_calibration": rng(D.calibration_normal_score_sd), "normal_score_sd_screened": rng(D.test_normal_score_sd),
        "acf_before_lags_1_3": [round(float(v), 2) for v in acf_b.mean(0)[:3]], "acf_after_lags_1_3": [round(float(v), 2) for v in acf_a.mean(0)[:3]],
        "law_level_spread": rng(law.tau_level_response_units, 1), "law_level_spread_median": round(float(law.tau_level_response_units.median()), 1),
        "law_log_sd_spread": rng(law.tau_log_sd), "law_log_sd_spread_median": round(float(law.tau_log_sd.median()), 2),
        "law_log_sd_upper": rng(law.tau_log_sd_upper), "law_correlation_used_in": int((law.correlation != 0).sum()),
        "law_correlation_range": rng(law.correlation[law.correlation != 0]),
        "law_level_spread_found_in": int(law.level_spread_found.sum()), "law_log_sd_spread_found_in": int(law.log_sd_spread_found.sum()),
        "shrinkage_location": rng(law.B_location), "shrinkage_scale": rng(law.B_scale),
        "final_scale_level": rng(law.final_s_level), "final_scale_volatility": rng(law.final_s_volatility),
        "final_location_level": rng(law.final_mu_level), "final_location_volatility": rng(law.final_mu_volatility),
        "ten_updates_level": int((law.updates_level >= 10).sum()), "ten_updates_volatility": int((law.updates_volatility >= 10).sum()),
        "reference_patients": rng(law.reference_patients, 0), "limits_implausible": data["limits"],
        "implausible_all": int(s.baseline_implausible.sum())}
    by_rot = s.groupby(["block", "split"])
    for a, name in ANALYSES.items():
        sel = s[s[SEL[a]]]
        counts = by_rot[SEL[a]].sum()
        res = {"selected": int(len(sel)), "percent": pct(len(sel), len(s), 2), "by_hospital": {h: int((sel.hospital == h).sum()) for h in ("A", "B")},
               "percent_by_hospital": {h: pct((sel.hospital == h).sum(), (s.hospital == h).sum(), 2) for h in ("A", "B")},
               "percent_by_rotation": rng(100 * by_rot[SEL[a]].mean(), 1),
               "rotations_with_a_selection": int((counts > 0).sum()), "max_in_a_rotation": int(counts.max()),
               "kinds": {k: int((sel[f"kind_{a}"] == k).sum()) for k in KIND_ORDER},
               "flat": int(sel.flat.sum()), "implausible_baseline": int(sel.baseline_implausible.sum()),
               "implausible_by_kind": {k: int((sel.baseline_implausible & (sel[f"kind_{a}"] == k)).sum()) for k in KIND_ORDER},
               "fio2_charted": int(sel.fio2_charted.sum()), "fio2_charted_percent": pct(sel.fio2_charted.sum(), len(sel)),
               "series_hours_median": float(sel.run_hours.median()),
               "by_length": {n: {"patients": int((s.length_group == n).sum()), "selected": int((sel.length_group == n).sum()),
                                 "percent": pct((sel.length_group == n).sum(), (s.length_group == n).sum(), 2)} for n in LENGTH_NAME},
               "sepsis": exact(s, SEL[a], "sepsis_ever"), "sepsis_A": exact(s, SEL[a], "sepsis_ever", scope="A"),
               "sepsis_B": exact(s, SEL[a], "sepsis_ever", scope="B"), "sepsis_after_series": exact(s, SEL[a], "sepsis_after"),
               "sepsis_plausible_baseline": exact(s[~(s.baseline_implausible & s[SEL[a]])], SEL[a], "sepsis_ever"),
               "sepsis_by_block_and_stay_quartile": exact(s, SEL[a], "sepsis_ever", by=("block", "stay_quartile")),
               "sepsis_by_kind": {k: proportion(s[s[f"kind_{a}"] == k]) for k in KIND_ORDER + ["not selected"]}}
        out[a] = res
    ts = s[s.selected_stage2]
    low, above, below, high = (ts[ts.kind_ts == k] for k in ("volatility low", "level above", "level below", "volatility high"))
    out["ts"]["description"] = {
        "also_first_stage": int((ts.selected_fs).sum()), "also_score_scale": int((ts.selected_ts0).sum()),
        "smallest_selected_radius": round(float(ts.radius_ts.min()), 2), "largest_unselected_radius": round(float(s[~s.selected_stage2].radius_ts.max()), 2),
        "volatility_low_flat": int(low.flat.sum()), "volatility_low_sd_median": round(float(low.window_sd.median()), 2),
        "volatility_low_mean_rate": rng(low.window_mean, 0), "volatility_low_mean_rate_median": round(float(low.window_mean.median()), 0),
        "level_above_mean_rate": rng(above.window_mean, 0), "level_above_mean_rate_quartiles": [round(float(v), 0) for v in above.window_mean.quantile([.25, .5, .75])],
        "level_above_offset": rng(above.level_estimate, 0), "level_above_offset_quartiles": [round(float(v), 0) for v in above.level_estimate.quantile([.25, .5, .75])],
        "level_below_mean_rate": rng(below.window_mean, 0), "level_below_offset": rng(below.level_estimate, 0),
        "volatility_high_sd_ratio": rng(np.exp(high.log_sd_estimate), 1), "volatility_high_sd_ratio_median": round(float(np.exp(high.log_sd_estimate).median()), 1),
        "window_sd_quartiles_selected": [round(float(v), 2) for v in ts.window_sd.quantile([.25, .5, .75])],
        "one_in": round(len(s) / len(ts))}
    out["analytic_selected"] = int(s.selected_analytic.sum())
    out["tolerance_selected"] = int(s.selected_tolerance.sum())
    out["ranking"] = ranking(s)
    return out


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

def span(lo, hi, digits=2):
    f = lambda v: (f"$-${abs(v):.{digits}f}" if round(v, digits) < 0 else f"{abs(v):.{digits}f}")
    return f"{f(lo)} to {f(hi)}"


def tables(data, numbers_, out):
    s, law = data["screen"], data["law"]
    D = pd.DataFrame([{k: v for k, v in d.items() if not isinstance(v, (list, np.ndarray))} for d in data["diag"]])
    rows, counts = [], []
    for block in data["blocks"]:
        g, d, l = s[s.block == block], D[D.block == block], law[law.block == block]
        rows.append(f"{block} & {len(g)} & {span(d.n_train.min(), d.n_train.max(), 0) if d.n_train.min() != d.n_train.max() else int(d.n_train.min())} & "
                    f"{span(d.m_test.min(), d.m_test.max(), 0) if d.m_test.min() != d.m_test.max() else int(d.m_test.min())} & "
                    f"{span(d.rho_hat.min(), d.rho_hat.max())} & {span(d.heldout_r2.min(), d.heldout_r2.max())} & "
                    f"{span(l.tau_level_response_units.min(), l.tau_level_response_units.max(), 1)} & {span(l.tau_log_sd.min(), l.tau_log_sd.max())} & "
                    f"{int(g.selected_fs.sum())} & {int(g.selected_stage2.sum())} \\\\")
        counts.append({"block": block, "hospital": g.hospital.iloc[0], "screened": len(g), "with_sepsis": int(g.sepsis_ever.sum()),
                       "first_stage": int(g.selected_fs.sum()), "first_stage_with_sepsis": int((g.selected_fs & (g.sepsis_ever == 1)).sum()),
                       "two_stage": int(g.selected_stage2.sum()), "two_stage_with_sepsis": int((g.selected_stage2 & (g.sepsis_ever == 1)).sum()),
                       "score_scale": int(g.selected_ts0.sum())})
    counts = pd.DataFrame(counts)
    counts.to_csv(out / "counts_by_block.csv", index=False)
    (s.groupby(["block", "split"]).agg(screened=("patient_id", "size"), first_stage=("selected_fs", "sum"), two_stage=("selected_stage2", "sum"),
                                       score_scale=("selected_ts0", "sum")).reset_index().to_csv(out / "counts_by_rotation.csv", index=False))
    n = numbers_
    rows.append("\\midrule")
    rows.append(f"All & {len(s)} & & & {span(*n['diagnostics']['working_correlation'])} & {span(*n['diagnostics']['heldout_r2'])} & "
                f"{span(*n['diagnostics']['law_level_spread'], 1)} & {span(*n['diagnostics']['law_log_sd_spread'])} & "
                f"{n['fs']['selected']} & {n['ts']['selected']} \\\\")
    (out / "tab_cinc_blocks.tex").write_text("\n".join(rows) + "\n")
    lines = [f"{r.block} & {r.screened} & {r.with_sepsis} & {r.two_stage} & {r.two_stage_with_sepsis} \\\\" for r in counts.itertuples()]
    lines.append("\\midrule")
    for name, g in (("System A", counts[counts.hospital == "A"]), ("System B", counts[counts.hospital == "B"]), ("Both", counts)):
        lines.append(f"{name} & {g.screened.sum()} & {g.with_sepsis.sum()} & {g.two_stage.sum()} & {g.two_stage_with_sepsis.sum()} \\\\")
    (out / "tab_cinc_outcome.tex").write_text("\n".join(lines) + "\n")
    lines = []
    for k in KIND_ORDER + ["not selected"]:
        f, t = n["fs"]["sepsis_by_kind"][k], n["ts"]["sepsis_by_kind"][k]
        cell = lambda p: f"{p['with_label']} of {p['patients']} & {p['percent']:.1f} ({p['interval'][0]:.1f} to {p['interval'][1]:.1f})"
        lines.append(f"{KIND_NAME[k]} & {cell(f)} & {cell(t)} \\\\")
    (out / "tab_cinc_kinds.tex").write_text("\n".join(lines) + "\n")
    lines = []
    for name in LENGTH_NAME:
        g = s[s.length_group == name]
        lines.append(f"{name} & {len(g)} & {pct(g.sepsis_ever.sum(), len(g)):.1f} & {pct(g.selected_fs.sum(), len(g)):.1f} & "
                     f"{int(g.selected_stage2.sum())} ({pct(g.selected_stage2.sum(), len(g), 2):.2f}) & {int(g.selected_ts0.sum())} ({pct(g.selected_ts0.sum(), len(g), 2):.2f}) \\\\")
    (out / "tab_cinc_lengths.tex").write_text("\n".join(lines) + "\n")
    lines = []
    for hours in RANK_HOURS:
        r = n["ranking"][str(hours)]
        if lines:
            lines.append("\\midrule")
        for name, text in RANK_NAME.items():
            cells = " & ".join(f"{100 * r['with_label_among_top'][name][j - 1] / (r['rotations'] * j):.1f}" for j in RANK_SHOWN)
            first = name == next(iter(RANK_NAME))                         # the group and its overall share on its first row
            group, overall = (f"{hours} hours", f"{r['percent']:.1f}") if first else ("", "")
            lines.append(f"{group} & {text} & {cells} & {overall} \\\\")
    (out / "tab_cinc_rank.tex").write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def selection_band(s, a):
    radius, sel = s[f"radius_{a}"].to_numpy(), s[SEL[a]].to_numpy(bool)
    inner, outer = float(radius[sel].min()), float(radius[~sel].max())
    return (inner, outer) if outer > inner else (0.5 * (inner + outer),) * 2


def draw_map(ax, s, a, lim):
    z = np.clip(s[list(PAIR[a])].to_numpy(), -lim, lim)
    sel = s[SEL[a]].to_numpy(bool)
    colour = C["normal_score"] if a == "fs" else C["two_stage"]
    for sign in (1, -1):
        ax.plot([-lim, lim], [-sign * lim, sign * lim], color=GRID, lw=0.6, zorder=1)
    many = sel.sum() > 1000
    ax.scatter(z[~sel, 0], z[~sel, 1], s=4, color=AXIS, linewidths=0, alpha=0.6, zorder=2, rasterized=True)
    ax.scatter(z[sel, 0], z[sel, 1], s=4 if many else 14, color=colour, alpha=0.5 if many else 0.95,
               edgecolors="none" if many else "white", linewidths=0 if many else 0.5, zorder=4, rasterized=many)
    inner, outer = selection_band(s, a)
    if outer > inner:
        ax.add_patch(Wedge((0, 0), outer, 0, 360, width=outer - inner, fc=RING, ec="none", zorder=1.5))
    for radius in sorted({inner, outer}):
        ax.add_patch(Circle((0, 0), radius, fill=False, ec=INK2, lw=0.7, zorder=5))
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal", adjustable="box")
    ticks = [-8, -4, 0, 4, 8] if lim >= 8 else [-5, 0, 5]
    ax.set_xticks(ticks); ax.set_yticks(ticks)
    ax.set_xlabel("Level score"); ax.set_ylabel("Volatility score")
    return int(sel.sum()), len(sel), inner, outer, int((np.abs(s[list(PAIR[a])].to_numpy()) > lim).any(axis=1).sum())


# Letters of the figures of the main paper.  A figure is drawn about 707 points wide and included at the width of the text
# (427.6 points), like the other figures of the paper, so that tick labels print at 6 points, keys at 6.7 and axis labels and
# titles at 7.3.
PAPER_WIDTH = 707.0
PAPER_LETTERS = {"font.family": "DejaVu Sans", "font.size": 12, "axes.titlesize": 12, "axes.labelsize": 12,
                 "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 11}


def save_paper_figure(fig, out, name, whole_width=False):
    """PDF and PNG of a figure of the paper, cut to what is drawn with 2 points around it and 7 above; with whole_width the
    figure keeps its width, so that two figures set one above the other at the width of the text have the same scale."""
    drawn = fig.get_tightbbox(fig.canvas.get_renderer())
    x0, x1 = (0.0, fig.get_figwidth()) if whole_width else (drawn.x0 - 2 / 72, drawn.x1 + 2 / 72)
    cut = Bbox.from_extents(x0, drawn.y0 - 2 / 72, x1, drawn.y1 + 7 / 72)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches=cut)
    plt.close(fig)


def draw_rank(ax, r, size=7.5, key=True, xlabel="Patients taken from the top of each rotation (in all)"):
    """Patients with the sepsis label among the k ranked highest in each rotation, for the four rankings of ranking().
    Returns the handles of the four curves."""
    k = np.arange(1, RANK_K + 1)
    overall = 100 * r["with_label"] / r["patients"]
    ax.axhline(overall, color=AXIS, lw=0.8, zorder=1)
    ax.annotate(f"All {r['patients']} patients: {overall:.1f}%", (1, overall), xytext=(0, 2.5), textcoords="offset points",
                ha="left", va="bottom", fontsize=size, color=MUTED)
    top, lines = 0.0, []
    for name, text in RANK_NAME.items():
        what, a = name.split("_")
        share = 100 * np.array(r["with_label_among_top"][name]) / (r["rotations"] * k)
        top = max(top, float(share.max()))
        lines += ax.plot(k, share, color=C["normal_score"] if a == "fs" else C["two_stage"], lw=1.9 if what == "radius" else 1.4,
                         ls="-" if what == "radius" else (0, (3.2, 1.8)), zorder=3 if what == "radius" else 2, label=text)
    ticks = (1, 2, 5, 10, 20, 50)
    ax.set_xscale("log")
    ax.set_xlim(0.93, RANK_K * 1.04)
    ax.set_xticks(ticks)
    ax.set_xticks([], minor=True)
    ax.set_xticklabels([f"{j}\n({r['rotations'] * j})" for j in ticks])
    ax.set_ylim(0, 5 * math.ceil((top + 1.5) / 5))
    ax.set_yticks(np.arange(0, ax.get_ylim()[1] + 0.1, 5))
    ax.set_xlabel(xlabel)
    ax.set_ylabel("With the sepsis label (%)")
    ax.grid(True, axis="y")
    if key:
        ax.legend(loc="upper right", bbox_to_anchor=(1.0, 1.0), borderaxespad=0.0, borderpad=0.15, labelspacing=0.25, handlelength=2.2,
                  fontsize=size, frameon=True, facecolor="white", edgecolor="none", framealpha=1.0)
    return lines


# Where panel (b) of the figure of the paper prints the number of two-stage selections of each kind (score units).
COUNT_PLACE = {"level above": (5.7, 3.95), "level below": (-5.9, 0.35), "volatility high": (0.0, 6.35), "volatility low": (-3.9, -6.35)}


def fig_patient_maps(s, out, rank=None):
    """Level and volatility scores of the screened patients: (a) first stage, (b) two-stage analysis.  With the result of
    ranking(), the figure of the paper: a third panel, (c) the sepsis label among the patients ranked highest (series ending
    within RANK_HOURS[0] hours), in one row with the two maps and with the letters of the figures of the paper."""
    handles = [Line2D([], [], ls="none", marker="o", ms=5.5, color=C["normal_score"], mec="white", label="Selected, first stage"),
               Line2D([], [], ls="none", marker="o", ms=5.5, color=C["two_stage"], mec="white", label="Selected, two-stage"),
               Line2D([], [], ls="none", marker="o", ms=4, color=AXIS, mec="white", label="Other screened patient"),
               Line2D([], [], color=INK2, lw=0.9, label=BOUNDARY_LABEL)]
    notes = {}
    if rank is None:
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.9))
        for ax, a, letter, lim in zip(axes, ("fs", "ts"), "ab", (9.0, 7.0)):
            n_sel, n, inner, outer, beyond = draw_map(ax, s, a, lim)
            ax.set_title(f"({letter}) {'First stage' if a == 'fs' else 'Two-stage'}: {n_sel} of {n} selected", loc="left")
            notes[a] = {"smallest_selected_radius": round(inner, 2), "largest_unselected_radius": round(outer, 2), "beyond_the_frame": beyond, "frame": lim}
        fig.tight_layout()
        fig.legend(handles=handles, loc="upper center", ncols=2, bbox_to_anchor=(0.5, 0.04), columnspacing=2.0)
        mf.save(fig, out, "cinc_patient_maps")
        return notes

    # Lengths in points.  Each panel has a column for its axis label and tick labels on its left; the two maps are squares and
    # panel (c) has their height, so that the three titles stand on one line; the keys are in one band under the panels.
    W, column, gap, edge, wide, over = PAPER_WIDTH, 39.0, 9.0, 3.0, 209.0, 13.0     # over: the last tick label of (c) beyond its axis
    side = (W - 2 * edge - over - 3 * column - 2 * gap - wide) / 2
    band, below, title = 31.0, 50.0, 21.0                  # keys; ticks and label under panel (c); title above a panel
    bottom = edge + band + 2 + below
    H = bottom + side + title + edge
    with plt.rc_context(PAPER_LETTERS):
        fig = plt.figure(figsize=(W / 72, H / 72))
        left = [edge + column, edge + 2 * column + side + gap, edge + 3 * column + 2 * side + 2 * gap]
        axes = [fig.add_axes([x / W, bottom / H, w / W, side / H]) for x, w in zip(left, (side, side, wide))]
        heads = []
        for ax, a, letter, lim in zip(axes, ("fs", "ts"), "ab", (9.0, 7.0)):
            n_sel, n, inner, outer, beyond = draw_map(ax, s, a, lim)
            heads.append(ax.set_title(f"({letter}) {'First stage' if a == 'fs' else 'Two-stage'}: {n_sel} selected", loc="left",
                                      x=-(column - 4) / side, pad=8))
            notes[a] = {"smallest_selected_radius": round(inner, 2), "largest_unselected_radius": round(outer, 2), "beyond_the_frame": beyond, "frame": lim}
        # numbers of two-stage selections by the coordinate and sign of the larger score: level above the baseline on the
        # right and below it on the left, volatility too high at the top and too low at the bottom
        kinds = s[s.selected_stage2].kind_ts.value_counts()
        for kind, (x, y) in COUNT_PLACE.items():
            axes[1].text(x, y, str(int(kinds.get(kind, 0))), color=C["two_stage"], fontsize=12, fontweight="bold", ha="center",
                         va="center", zorder=6)
        notes["ts"]["selected_by_kind"] = {kind: int(kinds.get(kind, 0)) for kind in COUNT_PLACE}
        curves = draw_rank(axes[2], rank[str(RANK_HOURS[0])], size=10, key=False, xlabel="Top $k$ of each rotation (patients in all)")
        heads.append(axes[2].set_title("(c) Sepsis label among the top-ranked", loc="left", x=-(column - 4) / wide, pad=8))
        handles[3] = Line2D([], [], color=INK2, lw=0.9, label="Selection boundary")
        keys = [fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(edge / W, edge / H), ncols=2, columnspacing=1.6,
                           handletextpad=0.4, borderaxespad=0.0, borderpad=0.0, labelspacing=0.35),
                fig.legend(handles=curves, loc="lower right", bbox_to_anchor=(1 - edge / W, edge / H), ncols=2, columnspacing=1.6,
                           handletextpad=0.5, borderaxespad=0.0, borderpad=0.0, labelspacing=0.35, handlelength=2.2)]
        fig.canvas.draw()
        box = [t.get_window_extent() for t in heads] + [k.get_window_extent() for k in keys]
        assert box[0].x1 < box[1].x0 and box[1].x1 < box[2].x0 and box[2].x1 <= fig.bbox.x1, "a title runs into the next panel"
        assert box[3].x1 < box[4].x0, "the two keys overlap"
        save_paper_figure(fig, out, "cinc_patient_maps_counts")
    return notes


def choose_trajectories(s):
    """Three two-stage selections, one of each of the three most frequent kinds, and one patient who is not selected.

    Within a kind the selected patients with a plausible fitted baseline are ordered by their two-stage radius and
    the one at the middle is shown.  The fourth panel is the patient at the median first-stage radius among those
    selected by neither analysis.  No panel is chosen by eye.
    """
    sel = s[s.selected_stage2]
    kinds = sel.kind_ts.value_counts().index[:3]
    rows = []
    for kind in kinds:
        g = sel[(sel.kind_ts == kind) & ~sel.baseline_implausible].sort_values(["radius_ts", "block", "patient_id"])
        rows.append((g.iloc[len(g) // 2], KIND_SHORT[kind]))
    rest = s[~s.selected_fs & ~s.selected_stage2].sort_values(["radius_fs", "block", "patient_id"])
    rows.append((rest.iloc[len(rest) // 2], "Not selected"))
    return rows


def fig_trajectories(rows, held, out):
    fig, axes = mf.panels(len(rows), ncols=4, height=2.25, width=7.2, sharey=True)
    test = held[held.role == "test"]
    record = []
    for ax, (letter, (row, label)) in zip(axes, zip("ABCD", rows)):
        d = test[(test.block == row.block) & (test.patient_id == row.patient_id)].sort_values("epoch")
        hours = np.arange(1, len(d) + 1)
        sd = np.exp(d.log_sd_hat.to_numpy())
        ax.fill_between(hours, d.mu_hat - 2 * sd, d.mu_hat + 2 * sd, color=FAINT, lw=0, zorder=1)
        ax.plot(hours, d.mu_hat, color=MUTED, lw=1.2, zorder=2)
        colour = C["two_stage"] if row.selected_stage2 else INK2
        ax.plot(hours, d.y, color=colour, lw=1.2, marker="o", ms=3.0, mec="white", mew=0.4, zorder=3)
        ax.set_title(f"{letter}. {label}\nest. {row.level_estimate:+.1f}, SD ×{math.exp(row.log_sd_estimate):.2f}", loc="left", fontsize=7.3)
        ax.grid(True, axis="y")
        ax.set_xlabel("Hour of the series")
        record.append({"panel": letter, "block": row.block, "split": int(row.split), "patient_id": row.patient_id, "description": label,
                       "hours": int(len(d)), "level_estimate": round(float(row.level_estimate), 1),
                       "sd_ratio": round(math.exp(row.log_sd_estimate), 2), "radius_two_stage": round(float(row.radius_ts), 2)})
    lo, hi = axes[0].get_ylim()
    axes[0].set_ylim(max(lo, 0), min(hi, 75))
    axes[0].set_ylabel("Respiratory rate (/min)")
    handles = [Line2D([], [], color=C["two_stage"], lw=1.2, marker="o", ms=3.0, label="Observed, selected by the two-stage analysis"),
               Line2D([], [], color=INK2, lw=1.2, marker="o", ms=3.0, label="Observed, not selected"),
               Line2D([], [], color=MUTED, lw=1.2, label="Fitted population mean"),
               Rectangle((0, 0), 1, 1, fc=FAINT, label="Fitted mean plus or minus 2 fitted SD")]
    fig.subplots_adjust(wspace=0.1)
    fig.legend(handles=handles, loc="upper center", ncols=2, bbox_to_anchor=(0.5, -0.07), columnspacing=2.0)
    mf.save(fig, out, "cinc_trajectories")
    return pd.DataFrame(record)


def fig_trajectories_paper(rows, held, out):
    """The four series of fig_trajectories as panels (d) to (g) of the figure of the paper: as wide as the row of the patient
    maps, with square panels and the letters of the figures of the paper."""
    W, column, gap, edge = PAPER_WIDTH, 39.0, 15.0, 3.0
    side = (W - 2 * edge - column - 3 * gap) / 4
    band, below, title = 31.0, 38.0, 37.0                  # keys; ticks and label under a panel; two title lines above it
    bottom = edge + band + 2 + below
    H = bottom + side + title + edge
    test = held[held.role == "test"]
    with plt.rc_context(PAPER_LETTERS):
        fig = plt.figure(figsize=(W / 72, H / 72))
        axes = [fig.add_axes([(edge + column + k * (side + gap)) / W, bottom / H, side / W, side / H]) for k in range(4)]
        low, high = [], []
        for ax, letter, (row, label) in zip(axes, "defg", rows):
            d = test[(test.block == row.block) & (test.patient_id == row.patient_id)].sort_values("epoch")
            hours = np.arange(1, len(d) + 1)
            sd = np.exp(d.log_sd_hat.to_numpy())
            ax.fill_between(hours, d.mu_hat - 2 * sd, d.mu_hat + 2 * sd, color=FAINT, lw=0, zorder=1)
            ax.plot(hours, d.mu_hat, color=MUTED, lw=1.5, zorder=2)
            colour = C["two_stage"] if row.selected_stage2 else INK2
            ax.plot(hours, d.y, color=colour, lw=1.5, marker="o", ms=4.0, mec="white", mew=0.5, zorder=3)
            ax.set_title(f"({letter}) {label}\nest. {row.level_estimate:+.1f}, SD ×{math.exp(row.log_sd_estimate):.2f}", loc="left",
                         x=0.0, pad=6, linespacing=1.15)
            ax.grid(True, axis="y")
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True, min_n_ticks=3))
            ax.set_xlabel("Hour of the series")
            low.append(min(float(d.y.min()), float((d.mu_hat - 2 * sd).min())))
            high.append(max(float(d.y.max()), float((d.mu_hat + 2 * sd).max())))
        span_ = max(high) - min(low)
        limits = (max(min(low) - 0.04 * span_, 0.0), min(max(high) + 0.04 * span_, 75.0))
        for k, ax in enumerate(axes):
            ax.set_ylim(*limits)
            if k:
                ax.tick_params(labelleft=False)
        axes[0].set_ylabel("Respiratory rate (/min)")
        handles = [Line2D([], [], color=C["two_stage"], lw=1.5, marker="o", ms=4.0, mec="white", mew=0.5,
                          label="Observed, selected by the two-stage analysis"),
                   Line2D([], [], color=INK2, lw=1.5, marker="o", ms=4.0, mec="white", mew=0.5, label="Observed, not selected"),
                   Line2D([], [], color=MUTED, lw=1.5, label="Fitted population mean"),
                   Rectangle((0, 0), 1, 1, fc=FAINT, label="Fitted mean plus or minus 2 fitted SD")]
        key = fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, edge / H), ncols=2, columnspacing=2.4,
                         handletextpad=0.5, borderaxespad=0.0, borderpad=0.0, labelspacing=0.35, handlelength=2.6)
        fig.canvas.draw()
        heads = [ax.title.get_window_extent() for ax in axes]
        assert all(a.x1 < b.x0 for a, b in zip(heads, heads[1:])) and heads[-1].x1 <= fig.bbox.x1, "a title runs into the next panel"
        assert key.get_window_extent().x0 >= 0 and key.get_window_extent().x1 <= fig.bbox.x1, "the key is wider than the figure"
        save_paper_figure(fig, out, "cinc_trajectories_defg", whole_width=True)


def fig_calibration_qq(quant, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.3), sharex=True, sharey=True)
    series = (("whitened_residual", C["analytic"], "Whitened residuals"), ("normal_score", C["normal_score"], "Normal scores (first stage)"))
    lim = 4.2
    for ax, (cohort, title) in zip(axes, (("calibration", "Calibration patients"), ("test", "Screened patients (held out)"))):
        ax.plot([-lim, lim], [-lim, lim], color=INK2, lw=0.7, zorder=4)
        for quantity, colour, _ in series:
            d = quant[(quant.cohort == cohort) & (quant.quantity == quantity)]
            for _, g in d.groupby(["block", "split"]):
                ax.plot(g.normal_quantile, g.empirical_quantile, color=colour, lw=0.5, alpha=0.3, zorder=2)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Standard normal quantile")
        ax.set_xlim(-3.5, 3.5); ax.set_ylim(-lim, lim)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True)
    axes[0].set_ylabel("Empirical quantile")
    handles = [Line2D([], [], color=c, lw=1.8, label=lab) for _, c, lab in series] + [Line2D([], [], color=INK2, lw=0.7, label="N(0,1)")]
    fig.tight_layout()
    fig.legend(handles=handles, loc="upper center", ncols=3, bbox_to_anchor=(0.5, 0.02), columnspacing=2.0)
    mf.save(fig, out, "cinc_calibration_qq")


def expected_acf(rho, lengths, lags, series=20000, seed=0):
    """Mean sample autocorrelation, computed as in run_application._mean_acf, of Gaussian AR(1) series with the given lengths."""
    r = np.random.default_rng(seed)
    n = r.choice(lengths, series)
    total, count = np.zeros(len(lags)), np.zeros(len(lags))
    for L in np.unique(n):
        k = int((n == L).sum())
        e = r.normal(size=(k, L))
        x = np.empty_like(e)
        x[:, 0] = e[:, 0]
        for t in range(1, L):
            x[:, t] = rho * x[:, t - 1] + math.sqrt(1 - rho**2) * e[:, t]
        x = x - x.mean(1, keepdims=True)
        for j, lag in enumerate(lags):
            if L > lag + 2:
                total[j] += ((x[:, lag:] * x[:, :-lag]).sum(1) / (x**2).sum(1)).sum(); count[j] += k
    return total / count


def fig_residual_dependence(diag, out):
    fig, ax = plt.subplots(figsize=(4.6, 3.3))
    lags = np.arange(1, len(diag[0]["acf_standardised_residuals"]) + 1)
    ax.axhline(0, color=AXIS, lw=0.8)
    for key, colour, label in (("acf_standardised_residuals", C["analytic"], "Standardised residuals"),
                               ("acf_whitened_residuals", C["normal_score"], "After AR(1) whitening")):
        values = np.array([d[key] for d in diag], float)
        for row in values:
            ax.plot(lags, row, color=colour, lw=0.5, alpha=0.2)
        ax.plot(lags, values.mean(0), color=colour, lw=1.8, marker="o", ms=5.5, mec="white", mew=1.0, label=label)
    rho = float(np.mean([d["rho_hat"] for d in diag]))
    lengths = np.concatenate([d["calibration_lengths"] for d in diag])
    model = expected_acf(rho, lengths, lags)
    ax.plot(lags, model, color=INK2, lw=0.9, ls=(0, (4, 2)), label=f"Expected under AR(1), correlation {rho:.2f},\nseries lengths of the calibration patients")
    ax.set_xticks(lags)
    ax.set_xlabel("Lag (hours)"); ax.set_ylabel("Mean sample autocorrelation")
    ax.grid(True, axis="y")
    fig.tight_layout()
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncols=1, bbox_to_anchor=(0.55, 0.02))
    mf.save(fig, out, "cinc_residual_dependence")
    return {"mean_working_correlation": round(rho, 2), "ar1_model_lags_1_3": [round(float(v), 2) for v in model[:3]]}


def fig_population_fit(held, out):
    held = held[held.role == "test"]                       # every eligible patient once, with networks that did not see it
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
    sd = np.exp(held.log_sd_hat)
    groups = pd.qcut(held.mu_hat, 10, duplicates="drop")
    x, y = held.groupby(groups, observed=True).mu_hat.mean(), held.groupby(groups, observed=True).y.mean()
    groups = pd.qcut(sd, 10, duplicates="drop")
    xs = sd.groupby(groups, observed=True).mean()
    ys = (held.y - held.mu_hat).groupby(groups, observed=True).std()
    for ax, (a, b, title, xl, yl) in zip(axes, ((x, y, "Mean", "Fitted mean (/min)", "Observed mean (/min)"),
                                                (xs, ys, "Standard deviation", "Fitted SD", "SD of residuals"))):
        lo, hi = min(a.min(), b.min()), max(a.max(), b.max())
        pad = 0.06 * (hi - lo if hi > lo else 1.0)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=INK2, lw=0.7)
        ax.plot(a, b, ls="none", marker="o", ms=6, color=INK2, mec="white", mew=1.0)
        ax.set_xlim(lo - pad, hi + pad); ax.set_ylim(lo - pad, hi + pad)
        ax.set_title(title, loc="left")
        ax.set_xlabel(xl); ax.set_ylabel(yl)
        ax.grid(True)
    fig.tight_layout()
    mf.save(fig, out, "cinc_population_fit")


def fig_patient_reference(s, law, out):
    """Estimated offsets of the screened patients and the fitted law of the offsets of typical patients, by rotation."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=False)
    panels = (("level_offset", "Estimated level offset (/min)", (-16, 16), "mu_level_response_units", "tau_level_response_units"),
              ("log_sd_offset", "Estimated log-SD offset", (-2.0, 2.0), "mu_log_sd", "tau_log_sd"))
    for ax, (col, label, lim, mu, tau) in zip(axes, panels):
        grid = np.linspace(*lim, 400)
        ax.hist(s[col].clip(*lim), bins=90, range=lim, density=True, color=AXIS, alpha=0.75, lw=0, zorder=1)
        for r in law.itertuples():
            ax.plot(grid, stats.norm.pdf(grid, getattr(r, mu), getattr(r, tau)), color=C["two_stage"], lw=0.5, alpha=0.3, zorder=2)
        ax.set_xlim(*lim); ax.set_xlabel(label)
        ax.grid(True, axis="y")
    axes[0].set_ylabel("Density")
    handles = [Rectangle((0, 0), 1, 1, fc=AXIS, alpha=0.75, label="Estimated offsets of the screened patients"),
               Line2D([], [], color=C["two_stage"], lw=1.2, label="Fitted law of the offsets of typical patients, one line per rotation")]
    fig.tight_layout()
    fig.legend(handles=handles, loc="upper center", ncols=1, bbox_to_anchor=(0.5, 0.02))
    mf.save(fig, out, "cinc_patient_reference")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    work, out = Path(a.work), Path(a.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "patient_level").mkdir(exist_ok=True)
    mf.style()
    data = load(work)
    n = numbers(data, work)
    s = data["screen"]
    n["figures"] = {"maps": fig_patient_maps(s, out / "figures", n["ranking"])}
    rows = choose_trajectories(s)
    shown = fig_trajectories(rows, data["held"], out / "figures")
    fig_trajectories_paper(rows, data["held"], out / "figures")
    shown.to_csv(out / "patient_level" / "trajectory_patients.csv", index=False)
    n["figures"]["trajectories"] = shown.drop(columns=["block", "split", "patient_id"]).to_dict(orient="records")
    fig_calibration_qq(data["quant"], out / "figures")
    n["figures"]["dependence"] = fig_residual_dependence(data["diag"], out / "figures")
    fig_population_fit(data["held"], out / "figures")
    fig_patient_reference(s, data["law"], out / "figures")
    tables(data, n, out)
    (out / "numbers.json").write_text(json.dumps(n, indent=1))
    print(json.dumps(n, indent=1))


if __name__ == "__main__":
    main()
