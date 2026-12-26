"""Figures 1 to 12 of the CinC 2019 application (Figure 12: the sepsis label among the patients ranked highest),
with figure_notes.md and the tables without patient identifiers, over all blocks (rotation
design, series of unequal length).

    python3 -I readme_figures.py --work <work> --out <work>/figures

Reads what report_cinc.py reads (that script is imported for the data and for the drawings that the paper uses)
and <work>/report/numbers.json.  Writes in <out>, as application/make_figures.py does for one cohort:

  figures (PDF and PNG)
    fig1_calibration_qq          the drawing of cinc_calibration_qq (Supplementary Figure S5 of the paper)
    fig2_residual_dependence     cinc_residual_dependence (Supplementary Figure S6)
    fig3_population_fit          cinc_population_fit (Supplementary Figure S7)
    fig4_patient_reference       cinc_patient_reference (Supplementary Figure S8)
    fig5_patient_map             level and volatility scores of the screened patients, first stage
    fig6_patient_map_two_stage   the same for the two-stage analysis
    fig5_6_patient_maps          the two side by side: panels (a) and (b) of Figure 5 of the paper, which report_cinc.py
                                 writes with the numbers selected in panel (b) (cinc_patient_maps_counts)
    fig7_signatures              reported signatures of the selected patients, with their unshrunken estimates
    fig8_trajectories            cinc_trajectories: the series of panels (d) to (g) of Figure 5 of the paper, which
                                 report_cinc.py writes as one row (cinc_trajectories_defg)
    fig9_analysis_agreement      patients selected by each analysis in each rotation
    fig10_discovery_curve        patients selected against the nominal level
    fig11_outcomes               sepsis label in selected and other patients
    fig11_outcomes_by_kind       the same by kind of selection, for the first stage and the two-stage analysis
    fig12_label_among_top        sepsis label among the patients ranked highest in each rotation, for four rankings:
                                 panel (c) of Figure 5 of the paper
  summary_by_rotation.csv       cohorts, diagnostics and numbers selected, one row per rotation
  agreement.csv                 selected by both analyses and by one only, one row per rotation
  discovery_curve.csv           patients selected at four nominal levels, by rotation and analysis (analytic,
                                first_stage, tolerance, two_stage: the two-stage procedure of the paper; the paper does
                                not report the tolerance-null analysis)
  outcome_summary.csv           patients with the sepsis label: all, selected, by kind of selection and not selected,
                                with exact 95% intervals; both hospital systems and each of them
  label_among_top.csv           patients with the sepsis label among the k ranked highest in each rotation, summed over
                                the rotations, for k = 1 to 50, four rankings and two limits on the end of the series
  figure_notes.md               what each figure shows, with the numbers
  readme_figures_numbers.json   numbers of the notes that numbers.json does not hold (Figure 7)

No file written here has a patient identifier.  The reported signature of a selected patient is its unshrunken
estimate multiplied by the ratio of the group-SLOPE fit to the radius of its pair (run_application.py); for the
two-stage analysis the fit is that of the two-stage pairs at the working level 0.9 q.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import report_cinc as rc                                    # noqa: E402  (data, style and the drawings of the paper)
from report_cinc import mf, plt, Line2D, Rectangle, exact_interval, C, INK2, MUTED, AXIS  # noqa: E402
from simulations.calibrated_slope import group_slope, joint_bh_penalties                   # noqa: E402

LEVELS = (0.01, 0.05, 0.10, 0.20)
WORKING_SHARE = 0.9
NAME = {"analytic": "Analytic Gaussian", "normal_score": "First stage", "two_stage": "Two-stage", "tolerance": "Tolerance null"}
KIND_ROWS = rc.KIND_ORDER + ["not selected"]


# ---------------------------------------------------------------------------
# Quantities that the stored files do not hold
# ---------------------------------------------------------------------------

def add_signatures(s, q):
    """Shrink factors and signatures of both analyses, from the stored pairs; the stored selections must be reproduced."""
    s = s.copy()
    for name in ("shrink_fs", "shrink_ts"):
        s[name] = 0.0
    for _, g in s.groupby(["block", "split"], sort=False):
        m = len(g)
        for a, share, column in (("fs", 1.0, "shrink_fs"), ("ts", WORKING_SHARE, "shrink_ts")):
            pairs = g[list(rc.PAIR[a])].to_numpy()
            fit = np.linalg.norm(group_slope(pairs, joint_bh_penalties(m, share * q)), axis=1)
            assert ((fit > 0) == g[rc.SEL[a]].to_numpy(bool)).all(), "the stored selection is not reproduced from the stored pairs"
            s.loc[g.index, column] = fit / np.maximum(np.linalg.norm(pairs, axis=1), 1e-12)
    for a in ("fs", "ts"):
        s[f"signature_level_{a}"] = s[f"shrink_{a}"] * s.level_estimate
        s[f"signature_log_sd_{a}"] = s[f"shrink_{a}"] * s.log_sd_estimate
    return s


def check_signatures(s, work, blocks):
    """The first-stage signatures computed here are those written by run_application.py."""
    worst = 0.0
    for block in blocks:
        stored = pd.read_csv(work / "blocks" / block / "run" / "results" / "patient_screening.csv")
        both = s[s.block == block].merge(stored[["split", "patient_id", "signature_level", "signature_log_sd"]], on=["split", "patient_id"],
                                         validate="one_to_one")
        worst = max(worst, float(np.abs(both.signature_level_fs - both.signature_level).max()),
                    float(np.abs(both.signature_log_sd_fs - both.signature_log_sd).max()))
    assert worst < 1e-9, worst
    return worst


def discovery_curve(s, work, blocks, q):
    """Patients selected per rotation at four nominal levels (the two-stage analysis at 0.9 times each level)."""
    rows = []
    for block in blocks:
        stored = pd.read_csv(work / "blocks" / block / "run" / "results" / "discovery_curve.csv")
        for r in stored[stored.analysis.isin(["normal_score", "analytic", "tolerance"])].itertuples():
            rows.append({"block": block, "split": int(r.split), "q": float(r.q), "analysis": r.analysis, "discoveries": int(r.discoveries)})
        for split, g in s[s.block == block].groupby("split"):
            for level in LEVELS:
                first = np.linalg.norm(group_slope(g[list(rc.PAIR["fs"])].to_numpy(), joint_bh_penalties(len(g), level)), axis=1) > 0
                kept = stored[(stored.split == split) & (np.isclose(stored.q, level)) & (stored.analysis == "normal_score")].discoveries
                assert int(first.sum()) == int(kept.iloc[0]), "the stored first-stage curve is not reproduced"
                two = np.linalg.norm(group_slope(g[list(rc.PAIR["ts"])].to_numpy(), joint_bh_penalties(len(g), WORKING_SHARE * level)), axis=1) > 0
                if level == q:
                    assert int(two.sum()) == int(g.selected_stage2.sum())
                rows.append({"block": block, "split": int(split), "q": level, "analysis": "two_stage", "discoveries": int(two.sum())})
    return pd.DataFrame(rows).sort_values(["block", "split", "q", "analysis"]).reset_index(drop=True)


def by_rotation(data, s):
    """One row per rotation: cohorts, diagnostics, fitted law of offsets and numbers selected; and the agreement table."""
    diag = pd.DataFrame([{k: v for k, v in d.items() if k not in ("calibration_lengths", "acf_standardised_residuals", "acf_whitened_residuals")}
                         for d in data["diag"]])
    for lag in (1, 2, 3):
        diag[f"acf_lag{lag}"] = [d["acf_standardised_residuals"][lag - 1] for d in data["diag"]]
        diag[f"acf_whitened_lag{lag}"] = [d["acf_whitened_residuals"][lag - 1] for d in data["diag"]]
    law = data["law"][["block", "split", "reference_patients", "rho_second_stage", "tau_level_response_units", "tau_log_sd", "correlation",
                       "final_mu_level", "final_s_level", "final_mu_volatility", "final_s_volatility", "updates_level", "updates_volatility"]]
    level_fs = np.abs(s.level_fs) >= np.abs(s.scale_fs)
    level_ts = np.abs(s.level_stage2) >= np.abs(s.scale_stage2)
    g = s.assign(both=s.selected_fs & s.selected_stage2, first_stage_only=s.selected_fs & ~s.selected_stage2, two_stage_only=~s.selected_fs & s.selected_stage2,
                 first_stage_level_larger=s.selected_fs & level_fs, first_stage_volatility_larger=s.selected_fs & ~level_fs,
                 two_stage_level_larger=s.selected_stage2 & level_ts, two_stage_volatility_larger=s.selected_stage2 & ~level_ts)
    counts = g.groupby(["block", "split"], sort=False).agg(
        screened=("selected_fs", "size"), first_stage=("selected_fs", "sum"), two_stage=("selected_stage2", "sum"), both=("both", "sum"),
        first_stage_only=("first_stage_only", "sum"), two_stage_only=("two_stage_only", "sum"), analytic=("selected_analytic", "sum"),
        tolerance=("selected_tolerance", "sum"), score_scale_reference=("selected_ts0", "sum"),
        first_stage_level_larger=("first_stage_level_larger", "sum"), first_stage_volatility_larger=("first_stage_volatility_larger", "sum"),
        two_stage_level_larger=("two_stage_level_larger", "sum"), two_stage_volatility_larger=("two_stage_volatility_larger", "sum"),
        median_series_hours=("n_epochs", "median")).reset_index()
    counts[counts.columns[2:-1]] = counts[counts.columns[2:-1]].astype(int)
    keep = ["block", "hospital", "split", "n_train", "n_calibration", "m_test", "heldout_r2", "rho_hat", "location_hat", "scale_hat",
            "calibration_normal_score_sd", "test_normal_score_sd", "acf_lag1", "acf_lag2", "acf_lag3", "acf_whitened_lag1", "acf_whitened_lag2",
            "acf_whitened_lag3"]
    summary = diag[keep].merge(law, on=["block", "split"], validate="one_to_one").merge(counts, on=["block", "split"], validate="one_to_one")
    assert (summary.m_test == summary.screened).all()
    agreement = counts[["block", "split", "screened", "both", "first_stage_only", "two_stage_only", "analytic", "tolerance", "score_scale_reference",
                        "first_stage_level_larger", "first_stage_volatility_larger", "two_stage_level_larger", "two_stage_volatility_larger"]]
    return summary.drop(columns=["screened"]), agreement


def outcome_summary(s):
    rows = []

    def add(scope, analysis, group, d):
        x, n = int(d.sepsis_ever.sum()), len(d)
        lo, hi = exact_interval(x, n) if n else (float("nan"),) * 2
        rows.append({"scope": scope, "analysis": analysis, "group": group, "patients": n, "with_sepsis": x,
                     "proportion": x / n if n else float("nan"), "lower": lo, "upper": hi})

    for scope, d in (("all", s), ("A", s[s.hospital == "A"]), ("B", s[s.hospital == "B"])):
        add(scope, "all", "all", d)
        for analysis, a in (("first_stage", "fs"), ("two_stage", "ts")):
            add(scope, analysis, "selected", d[d[rc.SEL[a]].to_numpy(bool)])
            for kind in KIND_ROWS:                                   # the four kinds of selection, then "not selected"
                add(scope, analysis, kind, d[d[f"kind_{a}"] == kind])
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Figures that the paper does not have
# ---------------------------------------------------------------------------

def fig_patient_map(s, a, name, out):
    lim = 9.0 if a == "fs" else 7.0
    fig, ax = plt.subplots(figsize=(4.3, 4.2))
    n_sel, n, inner, outer, beyond = rc.draw_map(ax, s, a, lim)
    ax.set_title(f"{'First stage' if a == 'fs' else 'Two-stage analysis'}: {n_sel} of {n} selected", loc="left")
    colour = C["normal_score"] if a == "fs" else C["two_stage"]
    handles = [Line2D([], [], ls="none", marker="o", ms=5.5, color=colour, mec="white", label="Selected"),
               Line2D([], [], ls="none", marker="o", ms=4, color=AXIS, mec="white", label="Other screened patient"),
               Line2D([], [], color=INK2, lw=0.9, label=rc.BOUNDARY_LABEL)]
    fig.tight_layout()
    fig.legend(handles=handles, loc="upper center", ncols=1, bbox_to_anchor=(0.5, 0.04))
    return mf.save(fig, out, name)


def signature_panel(ax, sel, tolerance, colour, a, dense):
    da, dc = tolerance["delta_a"], tolerance["delta_c"]
    ax.add_patch(Rectangle((-da, math.exp(-dc)), 2 * da, math.exp(dc) - math.exp(-dc), fc="#f0efec", ec=AXIS, lw=0.6, zorder=1))
    ax.axvline(0, color=AXIS, lw=0.8, zorder=1); ax.axhline(1, color=AXIS, lw=0.8, zorder=1)
    raw_x, raw_y = sel.level_estimate.to_numpy(), np.exp(sel.log_sd_estimate.to_numpy())
    x, y = sel[f"signature_level_{a}"].to_numpy(), np.exp(sel[f"signature_log_sd_{a}"].to_numpy())
    if dense:
        ax.plot(raw_x, raw_y, ls="none", marker="o", ms=1.6, color=MUTED, alpha=0.35, zorder=2, rasterized=True)
        ax.plot(x, y, ls="none", marker="o", ms=1.9, color=colour, alpha=0.5, zorder=3, rasterized=True)
    else:
        for p, r, u, v in zip(raw_x, raw_y, x, y):
            ax.plot([p, u], [r, v], color=AXIS, lw=0.6, zorder=2)
        ax.plot(raw_x, raw_y, ls="none", marker="o", ms=2.8, mfc="white", mec=MUTED, mew=0.6, zorder=3)
        ax.plot(x, y, ls="none", marker="o", ms=3.8, color=colour, mec="white", mew=0.5, zorder=4)
    ax.set_yscale("log")
    ax.grid(True)


def fig_signatures(s, tolerance, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5), sharex=True, sharey=True)
    first, second = s[s.selected_fs], s[s.selected_stage2]
    signature_panel(axes[0], first, tolerance, C["normal_score"], "fs", dense=True)
    signature_panel(axes[1], second, tolerance, C["two_stage"], "ts", dense=False)
    axes[0].set_title(f"(a) First stage: {len(first)} selected patients", loc="left")
    axes[1].set_title(f"(b) Two-stage analysis: {len(second)} selected patients", loc="left")
    both = pd.concat([first, second])
    xlim = float(np.ceil((np.abs(both.level_estimate).max() + 1) / 5) * 5)       # the frame holds every estimate
    ratios = np.exp(both.log_sd_estimate)
    lo, hi = 0.8 * float(ratios.min()), 1.25 * float(ratios.max())
    ticks = [r for r in (0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16) if lo <= r <= hi]
    for ax in axes:
        ax.set_xlim(-xlim, xlim); ax.set_ylim(lo, hi)
        ax.set_yticks(ticks); ax.set_yticks([], minor=True); ax.set_yticklabels([f"{r:g}" for r in ticks])
        ax.set_xlabel("Level departure (breaths per minute)")
    axes[0].set_ylabel("Ratio of residual standard deviations")
    handles = [Line2D([], [], ls="none", marker="o", ms=4, mfc="white", mec=MUTED, mew=0.8, label="Unshrunken estimate"),
               Line2D([], [], ls="none", marker="o", ms=6, color=C["normal_score"], mec="white", label="Reported signature, first stage"),
               Line2D([], [], ls="none", marker="o", ms=6, color=C["two_stage"], mec="white", label="Reported signature, two-stage"),
               Rectangle((0, 0), 1, 1, fc="#f0efec", ec=AXIS, lw=0.6, label="Tolerance region")]
    fig.tight_layout()
    fig.legend(handles=handles, loc="upper center", ncols=4, bbox_to_anchor=(0.5, 0.03), columnspacing=1.4, handletextpad=0.5)
    mf.save(fig, out, "fig7_signatures")
    shrink = lambda d, a: [round(float(v), 2) for v in d[f"shrink_{a}"].quantile([0.25, 0.5, 0.75])]
    return {"level_axis": xlim, "sd_ratio_axis": [round(lo, 4), round(hi, 2)],
            "shrink_factor_quartiles": {"first_stage": shrink(first, "fs"), "two_stage": shrink(second, "ts")},
            "sd_ratio_of_estimates": {"first_stage": [round(float(np.exp(first.log_sd_estimate).min()), 3), round(float(np.exp(first.log_sd_estimate).max()), 2)],
                                      "two_stage": [round(float(np.exp(second.log_sd_estimate).min()), 3), round(float(np.exp(second.log_sd_estimate).max()), 2)]},
            "level_of_estimates": {"first_stage": [round(float(first.level_estimate.min()), 1), round(float(first.level_estimate.max()), 1)],
                                   "two_stage": [round(float(second.level_estimate.min()), 1), round(float(second.level_estimate.max()), 1)]}}


def fig_analysis_agreement(agreement, blocks, out):
    position, centre, x = {}, {}, 0.0
    for block in blocks:
        splits = sorted(agreement[agreement.block == block].split)
        for k in splits:
            position[(block, k)] = x; x += 1.0
        centre[block] = x - 0.5 * len(splits) - 0.5
        x += 1.0
    xs = np.array([position[(b, k)] for b, k in zip(agreement.block, agreement.split)])
    first, two = agreement.both + agreement.first_stage_only, agreement.both + agreement.two_stage_only
    fig, (top, low) = plt.subplots(2, 1, figsize=(7.2, 4.3), sharex=True, gridspec_kw={"height_ratios": [2.1, 1.0], "hspace": 0.12})
    for values, key in ((agreement.analytic, "analytic"), (first, "normal_score"), (agreement.tolerance, "tolerance")):
        top.plot(xs, values, ls="none", marker="o", ms=3.4, color=C[key], mec="white", mew=0.4, label=NAME[key], zorder=3)
    low.bar(xs, two, width=0.78, color=C["two_stage"], label=NAME["two_stage"], zorder=3)
    sizes = sorted(set(int(v) for v in agreement.screened))
    top.set_ylabel(f"Patients selected per rotation\n(of {sizes[0]} to {sizes[-1]})")
    low.set_ylabel("Patients selected")
    top.set_ylim(0, None)
    low.set_ylim(0, max(1, two.max()) + 0.8)
    low.yaxis.set_major_locator(plt.MaxNLocator(integer=True, nbins=4))
    low.set_xticks([centre[b] for b in blocks]); low.set_xticklabels(blocks, fontsize=6.6)
    low.set_xlabel("Block (five rotations each); A and B are the two hospital systems")
    for ax in (top, low):
        ax.grid(True, axis="y"); ax.tick_params(axis="x", length=0)
        ax.set_xlim(-1.0, x - 1.0)
    handles, labels = top.get_legend_handles_labels()
    h2, l2 = low.get_legend_handles_labels()
    fig.legend(handles + h2, labels + l2, loc="upper center", ncols=4, bbox_to_anchor=(0.5, 0.0), columnspacing=1.6, handletextpad=0.5)
    return mf.save(fig, out, "fig9_analysis_agreement")


def fig_discovery_curve(curve, q, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1.5, 1.0], "wspace": 0.3})
    position = {level: k for k, level in enumerate(LEVELS)}
    axes[0].axvline(position[q], color=AXIS, lw=0.8)
    for ax, analyses in zip(axes, (mf.ANALYSES, ("two_stage",))):
        for j, analysis in enumerate(analyses):
            g = curve[curve.analysis == analysis].assign(level=lambda d: d.q.round(2)).groupby("level").discoveries
            mean, lo, hi = g.mean().reindex(LEVELS), g.min().reindex(LEVELS), g.max().reindex(LEVELS)
            x = [position[level] + (0.07 * (j - 1.5) if len(analyses) > 1 else 0.0) for level in LEVELS]
            ax.vlines(x, lo, hi, color=C[analysis], lw=0.9, alpha=0.6)
            ax.plot(x, mean, color=C[analysis], marker="o", ms=5.5, mec="white", mew=1.0, label=NAME[analysis])
        ax.set_xticks(range(len(LEVELS))); ax.set_xticklabels([f"{level:.2f}" for level in LEVELS])
        ax.set_xlabel("Nominal FDR level"); ax.set_ylim(bottom=0); ax.grid(True, axis="y")
    axes[0].set_ylabel("Patients selected per rotation")
    axes[0].set_title("(a) The four analyses", loc="left"); axes[1].set_title("(b) Two-stage analysis, enlarged", loc="left")
    axes[0].annotate("level of the analysis", (position[q], 1.0), xycoords=("data", "axes fraction"), xytext=(4, -2),
                     textcoords="offset points", color=INK2, fontsize=7.5, ha="left", va="top")
    axes[1].yaxis.set_major_locator(plt.MaxNLocator(integer=True, nbins=6))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncols=4, bbox_to_anchor=(0.5, -0.05), columnspacing=1.6, handletextpad=0.5)
    return mf.save(fig, out, "fig10_discovery_curve")


def interval_rows(ax, summary, rows):
    top = 0.0
    for k, (label, analysis, group, colour) in enumerate(rows):
        r = summary.loc[(analysis, group)]
        y = len(rows) - 1 - k
        ax.plot([100 * r.lower, 100 * r.upper], [y, y], color=colour, lw=1.6, solid_capstyle="butt", zorder=2)
        ax.plot([100 * r.proportion], [y], marker="o", ms=6.5, color=colour, mec="white", mew=1.0, zorder=3)
        ax.annotate(f"{int(r.with_sepsis)}/{int(r.patients)}", (100 * r.upper, y), xytext=(5, 0), textcoords="offset points",
                    va="center", fontsize=7.5, color=INK2, bbox={"fc": "white", "ec": "none", "pad": 0.8}, zorder=2.5)
        top = max(top, 100 * r.upper)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.grid(True, axis="x"); ax.tick_params(axis="y", length=0)
    return top


def fig_outcomes(summary, out):
    rows = [("All screened patients", "all", "all", INK2),
            ("First stage: selected", "first_stage", "selected", C["normal_score"]),
            ("First stage: not selected", "first_stage", "not selected", INK2),
            ("Two-stage: selected", "two_stage", "selected", C["two_stage"]),
            ("Two-stage: not selected", "two_stage", "not selected", INK2)]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), sharex=True, sharey=True)
    top = 0.0
    for ax, (scope, title) in zip(axes, (("all", "Both hospital systems"), ("A", "Hospital system A"), ("B", "Hospital system B"))):
        top = max(top, interval_rows(ax, summary[summary.scope == scope].set_index(["analysis", "group"]), rows))
        ax.set_title(title, loc="left")
    axes[0].set_xlim(0, 1.32 * top)
    axes[1].set_xlabel("Patients with the sepsis label (%), with exact 95% interval")
    fig.tight_layout()
    return mf.save(fig, out, "fig11_outcomes")


def fig_outcomes_by_kind(summary, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharex=True, sharey=True)
    both = summary[summary.scope == "all"].set_index(["analysis", "group"])
    overall = 100 * float(both.loc[("all", "all")].proportion)
    top = 0.0
    for ax, (analysis, title, colour) in zip(axes, (("first_stage", "(a) First stage", C["normal_score"]),
                                                    ("two_stage", "(b) Two-stage analysis", C["two_stage"]))):
        ax.axvline(overall, color=MUTED, lw=0.8, ls=(0, (4, 2)), zorder=1)
        rows = [(rc.KIND_NAME[k], analysis, k, INK2 if k == "not selected" else colour) for k in KIND_ROWS]
        top = max(top, interval_rows(ax, both, rows))
        ax.set_title(title, loc="left")
        ax.set_xlabel("Patients with the sepsis label (%)")
    axes[0].set_xlim(0, 1.25 * top)
    handles = [Line2D([], [], color=INK2, lw=1.6, marker="o", ms=6.5, mec="white", mew=1.0, label="Proportion with exact 95% interval"),
               Line2D([], [], color=MUTED, lw=0.8, ls=(0, (4, 2)), label=f"All screened patients ({overall:.1f}%)")]
    fig.tight_layout()
    fig.legend(handles=handles, loc="upper center", ncols=2, bbox_to_anchor=(0.5, 0.02), columnspacing=2.0)
    return mf.save(fig, out, "fig11_outcomes_by_kind")


def fig_label_among_top(ranking, out):
    """Panel (c) of Figure 5 of the paper on its own."""
    fig, ax = plt.subplots(figsize=(4.4, 3.4))
    rc.draw_rank(ax, ranking[str(rc.RANK_HOURS[0])])
    fig.tight_layout()
    return mf.save(fig, out, "fig12_label_among_top")


RANK_COLUMN = {"level_fs": "first_stage_level_score", "radius_fs": "first_stage_radius",
               "level_ts": "two_stage_level_score", "radius_ts": "two_stage_radius"}


def label_among_top(ranking):
    """Counts behind Figure 12 and Supplementary Table S23: one row per limit on the end of the series and k."""
    rows = []
    for hours in rc.RANK_HOURS:
        r = ranking[str(hours)]
        for k in range(1, ranking["largest_k"] + 1):
            row = {"series_ends_within_hours": hours, "patients": r["patients"], "patients_with_label": r["with_label"],
                   "k": k, "patients_taken": r["rotations"] * k}
            row.update({RANK_COLUMN[name]: r["with_label_among_top"][name][k - 1] for name in rc.RANK_NAME})
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Notes
# ---------------------------------------------------------------------------

def notes(n, summary, agreement, curve, outcome, extra, info, out):
    c, d, fs, ts = n["cohort"], n["diagnostics"], n["fs"], n["ts"]
    span = lambda v, f="{:g}": (f + " to " + f).format(v[0], v[1])
    total = lambda column: int(agreement[column].sum())
    m = total("screened")
    o = outcome[outcome.scope == "all"].set_index(["analysis", "group"])
    share = lambda analysis, group: f"{int(o.loc[(analysis, group)].with_sepsis)} of {int(o.loc[(analysis, group)].patients)} " \
                                    f"({100 * o.loc[(analysis, group)].proportion:.1f}%)"
    kinds = lambda block: ", ".join(f"{rc.KIND_NAME[k].lower()} {block['kinds'][k]}" for k in rc.KIND_ORDER)
    by_kind = lambda analysis: "; ".join(f"{rc.KIND_NAME[k].lower()} {share(analysis, k)}" for k in rc.KIND_ORDER)
    means = curve.assign(level=curve.q.round(2)).groupby(["analysis", "level"]).discoveries.sum().unstack()
    row = lambda analysis: ", ".join(f"{int(means.loc[analysis, level])} at {level:.2f}" for level in LEVELS)
    maps, traj = n["figures"]["maps"], n["figures"]["trajectories"]
    rk = n["ranking"]
    r48, r60, rec = rk[str(rc.RANK_HOURS[0])], rk[str(rc.RANK_HOURS[1])], rk["records"]
    shown = lambda r, name: ", ".join(f"{r['percent_among_top'][name][str(k)]:.1f}" for k in rc.RANK_SHOWN)
    diff = lambda r, a, b: r["differences"][f"{a} minus {b}"]
    mean = lambda d: f"{d['mean_over_k']:.1f} ({d['mean_over_k_interval'][0]:.1f} to {d['mean_over_k_interval'][1]:.1f})"
    same = lambda r: ", ".join(str(r["with_label_among_as_many_as_selected"][name]) for name in rc.RANK_NAME)
    quartiles = lambda v: ", ".join(f"{x:g}" for x in v)
    by_length = rec["with_label_percent_by_series_hours"]
    shorter = [by_length[name] for name in rc.LENGTH_NAME[:-1]]
    rr, rl = diff(r48, "radius_ts", "radius_fs"), diff(r48, "radius_ts", "level_ts")
    assert rl["not_larger_at"] == list(range(1, len(rl["not_larger_at"]) + 1))
    lines = [
        "# Figure notes: respiratory rate in the PhysioNet/CinC Challenge 2019 data", "",
        f"**Settings.** Nominal level {info['q']:g}, within each rotation (the two-stage analysis works at {WORKING_SHARE:g} times that "
        f"level); level tolerance {info['tolerance']['delta_a']:g} breaths per minute and tolerated SD ratio "
        f"{math.exp(info['tolerance']['delta_c']):.2f} for the tolerance-null analysis, which the workflow computes and the paper does not report.", "",
        f"**Cohort.** The training sets of the challenge hold the records of {info['read_all']} patients of two hospital systems, A and B. "
        f"The {info['design']} randomly drawn patients of system B on whom the response and the covariates were chosen take no further "
        f"part. Of the other {sum(c['analysis_patients'].values())} ({c['analysis_patients']['A']} of system A, {c['analysis_patients']['B']} "
        f"of system B), {c['eligible_all']} are eligible ({c['eligible']['A']} and {c['eligible']['B']}): heart rate, mean arterial "
        f"pressure, oxygen saturation, respiratory rate and the four patient variables are all recorded for at least {c['minimum_hours']} "
        f"consecutive hours. The other {sum(c['analysis_patients'].values()) - c['eligible_all']} have no such run. A patient's series is "
        f"the first such run, kept whole: {c['series_hours']['min']} to {c['series_hours']['max']} hours, with quartiles "
        f"{c['series_hours']['q25']:g}, {c['series_hours']['median']:g} and {c['series_hours']['q75']:g}. The eligible patients of a "
        f"hospital system are divided at random into blocks of {span(c['block_sizes'])} patients ({c['blocks']['A']} blocks of system A, "
        f"{c['blocks']['B']} of system B), and the patients of a block at random into five folds. In each of the {c['rotations']} rotations "
        f"one fold is screened, the next is the calibration cohort and the other three are the training patients "
        f"({span(c['training_per_rotation'])} training, {span(c['calibration_per_rotation'])} calibration and "
        f"{span(c['screened_per_rotation'])} screened patients). Every eligible patient is screened once, with networks and a calibration "
        f"cohort that do not contain it. Blocks and folds are drawn from the seeds {info['block_seed']} and {info['split_seed']}.", "",
        "**Reading.** Figures 1 to 4 are diagnostics. FDR is targeted within "
        "each rotation; numbers summed over rotations and blocks, and the attribution of a selection to the coordinate of larger score, "
        "are descriptive. `fig1` to `fig4`, `fig5_6_patient_maps`, `fig8` and `fig12` are the drawings of the paper (Supplementary Figures S5 to S8, and "
        "panels (a) and (b), (d) to (g) and (c) of Figure 5 of the main text). The tables beside this file hold "
        "the numbers by rotation: "
        "`summary_by_rotation.csv` (cohort sizes, working correlation, first-stage location and scale, SD of the normal scores, fitted law "
        "of offsets, final standardisation, numbers selected), `agreement.csv`, `discovery_curve.csv` and `outcome_summary.csv`; "
        "`label_among_top.csv` holds the counts of Figure 12. In "
        "them `first_stage` and `two_stage` are the two analyses of the paper and `score_scale_reference` is the score-scale reference of "
        "its simulation study. The data have no diagnosis group, so the summary by cancer type of the README has no counterpart here.", "",
        "## Diagnostics", "",
        f"- **Figure 1** (`fig1_calibration_qq`). Quantiles of the whitened residuals against the standard normal law, before (grey) "
        "and after (orange) the first calibration stage, one line per rotation. Left: calibration patients. Right: screened patients, "
        f"who were not used for calibration. SD of the normal scores: calibration {span(d['normal_score_sd_calibration'])}, screened "
        f"{span(d['normal_score_sd_screened'])}, where one would be expected if patients shared one location and scale. The whitened "
        "residuals have heavier tails than the Gaussian law, so the analytic and tolerance-null analyses are not calibrated.",
        f"- **Figure 2** (`fig2_residual_dependence`). Mean autocorrelation of the residuals of calibration patients, one thin line per "
        f"rotation. Working correlation of the first stage: {span(d['working_correlation'])}. Means over rotations at lags 1 to 3: "
        f"{', '.join(f'{v:g}' for v in d['acf_before_lags_1_3'])} before whitening and "
        f"{', '.join(f'{v:g}' for v in d['acf_after_lags_1_3'])} after. An AR(1) model with the mean working correlation "
        f"({n['figures']['dependence']['mean_working_correlation']:g}) and the series lengths of the calibration patients gives "
        f"{', '.join(f'{v + 0.0:g}' for v in n['figures']['dependence']['ar1_model_lags_1_3'])} before whitening (dashed line): whitening "
        "removes the lag-one autocorrelation, but the dependence decays more slowly than the AR(1) working model implies.",
        f"- **Figure 3** (`fig3_population_fit`). Screened patients, in tenths of the fitted values: observed against fitted mean, and SD "
        f"of the residuals against fitted SD. The fitted mean is calibrated on average. Its held-out R2 is {span(d['heldout_r2'])} by "
        f"rotation (median {d['heldout_r2_median']:g}): the networks explain little of the variation between patients.",
        f"- **Figure 4** (`fig4_patient_reference`). Estimated level and log-SD offsets of the screened patients, with the fitted law of the "
        f"offsets of typical patients of each rotation. Standard deviation of the fitted law: {span(d['law_level_spread'])} breaths per "
        f"minute for the level (median {d['law_level_spread_median']:g}) and {span(d['law_log_sd_spread'])} for the log SD (median "
        f"{d['law_log_sd_spread_median']:g}); a spread was found in both coordinates in all {d['law_level_spread_found_in']} rotations, and a "
        f"correlation between the two offsets was used in {d['law_correlation_used_in']} of them ({span(d['law_correlation_range'])}). The "
        f"final standardisation fitted a scale of {span(d['final_scale_level'])} to the level coordinate and {span(d['final_scale_volatility'])} "
        "to the volatility coordinate. The histograms include the sampling error of the estimates, which the fitted laws exclude. A spread "
        "of this size is consistent with patient-level baseline error, dependence error or persistent differences between patients; the "
        "figure does not say which.", "",
        "## Discoveries", "",
        f"- **Figure 5** (`fig5_patient_map`; with Figure 6 in `fig5_6_patient_maps`). First-stage level and volatility scores of the "
        f"screened patients; {fs['selected']} of {m} selected ({fs['percent']:.1f}%; by rotation {span(fs['percent_by_rotation'])}%). Larger "
        f"score: {kinds(fs)}. The selection boundary differs between rotations: no patient inside the inner circle is selected, every patient "
        f"outside the outer circle is, and between them it depends on the rotation (radii {maps['fs']['smallest_selected_radius']:.2f} and "
        f"{maps['fs']['largest_unselected_radius']:.2f}; {maps['ts']['smallest_selected_radius']:.2f} and "
        f"{maps['ts']['largest_unselected_radius']:.2f} in Figure 6). Scores beyond the frame are drawn on it "
        f"({maps['fs']['beyond_the_frame']} patients; {maps['ts']['beyond_the_frame']} in Figure 6). Which coordinate is larger is a "
        "description; no error rate is claimed for it.",
        f"- **Figure 6** (`fig6_patient_map_two_stage`). The same for the two-stage analysis: {ts['selected']} patients selected "
        f"({ts['percent']:.1f}%), in {ts['rotations_with_a_selection']} of {c['rotations']} rotations and at most {ts['max_in_a_rotation']} in "
        f"one; {total('both')} by both analyses, {total('first_stage_only')} by the first stage only, {total('two_stage_only')} by the "
        f"two-stage analysis only. Larger score: {kinds(ts)}. {ts['flat']} of the selected patients have a flat series (SD of the respiratory "
        f"rate at most {rc.FLAT_SD:g} breaths per minute), against {c['flat_series']} of all {m} screened patients. By length of the series the "
        "two-stage analysis selects " + ", ".join(f"{v['percent']:.1f}% ({k} hours)" for k, v in ts["by_length"].items()) + ".",
        f"- **Figure 7** (`fig7_signatures`). Reported signatures of the selected patients in effect units, with their unshrunken "
        "estimates: (a) first stage, (b) two-stage analysis, where each signature is joined to its estimate. The shaded rectangle is the "
        "tolerance region. The signature of a selected patient is its estimate multiplied by the ratio of the group-SLOPE fit to the "
        f"radius of its pair; the quartiles of that ratio are {', '.join(f'{v:g}' for v in extra['signatures']['shrink_factor_quartiles']['first_stage'])} "
        f"for the first stage and {', '.join(f'{v:g}' for v in extra['signatures']['shrink_factor_quartiles']['two_stage'])} for the two-stage "
        "analysis. The estimates are not corrected for selection and carry no intervals.",
        "- **Figure 8** (`fig8_trajectories`). Hourly respiratory rate with the fitted population mean and a band of two fitted SDs. "
        "Panels A to C are patients selected by the two-stage analysis, one of each of its three most frequent kinds: among the selected "
        "patients of a kind with a plausible fitted baseline, the one at the middle of the order of the two-stage radii. Panel D is the "
        "patient at the median first-stage radius among those selected by neither analysis. Titles give the unshrunken level estimate and "
        "the ratio of the residual to the fitted SD: " + "; ".join(f"{t['panel']} {t['description'].lower()}, {t['hours']} hours" for t in traj)
        + ". The data are open (Creative Commons Attribution 4.0).",
        f"- **Figure 9** (`fig9_analysis_agreement`). Patients selected by each analysis in each rotation. Totals over the {c['rotations']} "
        f"rotations: analytic {total('analytic')}, first stage {total('both') + total('first_stage_only')}, two-stage "
        f"{total('both') + total('two_stage_only')}, tolerance null {total('tolerance')}. The gap between the analytic and the calibrated "
        "analyses is informative about calibration, not about patients. The analytic and tolerance-null analyses rest on the Gaussian "
        "model, which Figure 1 does not support in the tails; they are descriptive here.",
        f"- **Figure 10** (`fig10_discovery_curve`). Patients selected per rotation against the nominal level: mean over rotations, with "
        f"the range; the two-stage analysis works at {WORKING_SHARE:g} times each level. Totals over the rotations: analytic "
        f"{row('analytic')}; first stage {row('normal_score')}; tolerance null {row('tolerance')}; two-stage {row('two_stage')}. "
        f"Descriptive; the analysis uses the level {info['q']:g}.", "",
        "## Outcome", "",
        f"- **Figure 11** (`fig11_outcomes`, `fig11_outcomes_by_kind`). Patients with the sepsis label in at least one hour of the record, "
        f"with exact 95% intervals: {share('all', 'all')} of the screened patients. Two-stage analysis: {share('two_stage', 'selected')} of "
        f"the selected against {share('two_stage', 'not selected')} of the others; common odds ratio, estimated conditionally with stratification "
        f"by block, {ts['sepsis']['odds_ratio']:.2f} ({ts['sepsis']['or_lower']:.2f} to {ts['sepsis']['or_upper']:.2f}); "
        f"{ts['sepsis_A']['odds_ratio']:.2f} and {ts['sepsis_B']['odds_ratio']:.2f} in the two hospital systems. First stage: "
        f"{share('first_stage', 'selected')} against {share('first_stage', 'not selected')}; odds ratio {fs['sepsis']['odds_ratio']:.2f} "
        f"({fs['sepsis']['or_lower']:.2f} to {fs['sepsis']['or_upper']:.2f}). By kind of selection, two-stage: {by_kind('two_stage')}; "
        f"first stage: {by_kind('first_stage')}. The label took no part in the screen; the figure describes the discovery sets and "
        "does not validate the error rate of the screen.",
        f"- **Figure 12** (`fig12_label_among_top`; panel (c) of Figure 5 of the paper). Patients with the sepsis label among the k "
        f"patients ranked highest in each rotation, k = 1 to {rk['largest_k']}, for four rankings: the absolute level score and the radius "
        f"of the pair, of the first stage and of the two-stage analysis. The patients ranked are those whose series ends within the first "
        f"{rc.RANK_HOURS[0]} hours of the record: {r48['patients']} patients, {r48['patients_per_rotation'][0]} to "
        f"{r48['patients_per_rotation'][1]} in a rotation, {r48['with_label']} with the label ({r48['percent']:.1f}%). Percentages with the "
        f"label at k = {', '.join(str(k) for k in rc.RANK_SHOWN)} ({r48['rotations']} k patients in all): first-stage level score "
        f"{shown(r48, 'level_fs')}; first-stage radius {shown(r48, 'radius_fs')}; two-stage level score {shown(r48, 'level_ts')}; two-stage "
        f"radius {shown(r48, 'radius_ts')}. The two-stage radius gives a larger share than the first-stage radius for {rr['larger_for']} of "
        f"the {rk['largest_k']} values of k, by {mean(rr)} percentage points on average (95% percentile interval from {rk['samples']} samples "
        f"of the rotations drawn with replacement), and a larger share than the two-stage level score for {rl['larger_for']} values "
        f"(not for k = 1 to {len(rl['not_larger_at'])}), by {mean(rl)} on average. Two-stage against first-stage level score: "
        f"{mean(diff(r48, 'level_ts', 'level_fs'))}; first-stage radius against first-stage level score: "
        f"{mean(diff(r48, 'radius_fs', 'level_fs'))}. With as many patients as the two-stage analysis selects "
        f"({r48['two_stage_selected']}), the four rankings give {same(r48)} patients with the label. With series that end within "
        f"{rc.RANK_HOURS[1]} hours ({r60['patients']} patients, {r60['with_label']} with the label): two-stage radius against first-stage "
        f"radius {mean(diff(r60, 'radius_ts', 'radius_fs'))}, larger for {diff(r60, 'radius_ts', 'radius_fs')['larger_for']} values of k. "
        f"The limit keeps series with and without the label similar in length (quartiles {quartiles(r48['series_hours_quartiles']['with_label'])} "
        f"hours with the label and {quartiles(r48['series_hours_quartiles']['without_label'])} without it). Among all screened patients "
        f"{by_length[rc.LENGTH_NAME[-1]]:.1f}% of those with a series of 48 hours or more have the label, against {min(shorter):.1f}% to "
        f"{max(shorter):.1f}% in the classes of shorter series, and the first-stage radius increases with the length of the series (rank "
        f"correlation {rec['rank_correlation_of_radius_with_series_hours']['fs']:.3f}; two-stage radius "
        f"{rec['rank_correlation_of_radius_with_series_hours']['ts']:.2f}).", "",
        "## Fitted baseline of the selected patients", "",
        f"- A fitted baseline is called implausible if the mean fitted value of the series lies outside the central 99% of all screened "
        f"patients ({d['limits_implausible']['fitted_mean_central_99'][0]:.1f} to {d['limits_implausible']['fitted_mean_central_99'][1]:.1f} "
        f"breaths per minute) or the median fitted SD above their 99.5th percentile ({d['limits_implausible']['fitted_sd_99_5']:.1f}). This "
        f"holds for {d['implausible_all']} of {m} screened patients, {fs['implausible_baseline']} of the {fs['selected']} selected by the "
        f"first stage and {ts['implausible_baseline']} of the {ts['selected']} selected by the two-stage analysis. These selections are "
        "failures of the population networks rather than departures of the patient, and the screen cannot tell the two apart.",
    ]
    (out / "figure_notes.md").write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    work, out = Path(a.work), Path(a.out)
    figures = out
    figures.mkdir(parents=True, exist_ok=True)
    mf.style()
    data = rc.load(work)
    n = json.loads((work / "report" / "numbers.json").read_text())
    info = json.loads((work / "blocks" / data["blocks"][0] / "run" / "results" / "split_diagnostics.json").read_text())
    q = float(info["q"])
    cohort = json.loads((work / "cohort_summary.json").read_text())
    manifest = json.loads((HERE / "cinc2019" / "data_manifest.json").read_text())
    roles = pd.read_csv(HERE / "cinc2019" / "design_roles_setB.csv")
    design = int((roles.role != "locked").sum())             # patients of system B on whom the design was chosen
    assert len(roles) == manifest["training_setB"]["files"] and len(roles) - design == cohort["hospitals"]["B"]["patients_read"]
    info.update(block_seed=cohort["block_seed"], split_seed=cohort["split_seed"], design=design,
                read_all=manifest["training_setA"]["files"] + manifest["training_setB"]["files"])
    assert info["read_all"] == design + sum(v["patients_read"] for v in cohort["hospitals"].values())
    assert {h: v["patients_read"] for h, v in cohort["hospitals"].items()} == n["cohort"]["analysis_patients"], "cohort_summary.json and numbers.json differ"
    s = add_signatures(data["screen"], q)
    worst = check_signatures(s, work, data["blocks"])

    # the drawings that the paper uses, under the numbers of the README
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        rc.fig_calibration_qq(data["quant"], tmp)
        rc.fig_residual_dependence(data["diag"], tmp)
        rc.fig_population_fit(data["held"], tmp)
        rc.fig_patient_reference(s, data["law"], tmp)
        rc.fig_patient_maps(s, tmp)
        shown = rc.fig_trajectories(rc.choose_trajectories(s), data["held"], tmp)
        for old, new in (("cinc_calibration_qq", "fig1_calibration_qq"), ("cinc_residual_dependence", "fig2_residual_dependence"),
                         ("cinc_population_fit", "fig3_population_fit"), ("cinc_patient_reference", "fig4_patient_reference"),
                         ("cinc_patient_maps", "fig5_6_patient_maps"), ("cinc_trajectories", "fig8_trajectories")):
            for ext in ("pdf", "png"):
                shutil.copyfile(tmp / f"{old}.{ext}", figures / f"{new}.{ext}")
    assert shown.drop(columns=["block", "split", "patient_id"]).to_dict(orient="records") == n["figures"]["trajectories"]

    fig_patient_map(s, "fs", "fig5_patient_map", figures)
    fig_patient_map(s, "ts", "fig6_patient_map_two_stage", figures)
    extra = {"signatures": fig_signatures(s, info["tolerance"], figures), "largest_difference_from_stored_signatures": worst}

    summary, agreement = by_rotation(data, s)
    curve = discovery_curve(s, work, data["blocks"], q)
    outcome = outcome_summary(s)
    fig_analysis_agreement(agreement, data["blocks"], figures)
    fig_discovery_curve(curve, q, figures)
    fig_outcomes(outcome, figures)
    fig_outcomes_by_kind(outcome, figures)
    fig_label_among_top(n["ranking"], figures)
    among_top = label_among_top(n["ranking"])

    # the numbers of the paper are those of these tables
    assert int(agreement.both.sum() + agreement.first_stage_only.sum()) == n["fs"]["selected"]
    assert int(agreement.both.sum() + agreement.two_stage_only.sum()) == n["ts"]["selected"]
    assert int(agreement.analytic.sum()) == n["analytic_selected"] and int(agreement.tolerance.sum()) == n["tolerance_selected"]
    assert int(agreement.score_scale_reference.sum()) == n["ss"]["selected"]
    both = outcome[outcome.scope == "all"].set_index(["analysis", "group"])
    assert int(both.loc[("two_stage", "selected")].with_sepsis) == n["ts"]["sepsis"]["selected_with_event"]
    assert int(both.loc[("two_stage", "not selected")].with_sepsis) == n["ts"]["sepsis"]["others_with_event"]
    assert int(both.loc[("first_stage", "not selected")].with_sepsis) == n["fs"]["sepsis"]["others_with_event"]
    assert int(both.loc[("first_stage", "selected")].with_sepsis) == n["fs"]["sepsis"]["selected_with_event"]
    for kind in rc.KIND_ORDER:
        assert int(both.loc[("two_stage", kind)].patients) == n["ts"]["kinds"][kind]
        assert int(both.loc[("two_stage", kind)].with_sepsis) == n["ts"]["sepsis_by_kind"][kind]["with_label"]
        assert int(both.loc[("first_stage", kind)].with_sepsis) == n["fs"]["sepsis_by_kind"][kind]["with_label"]

    summary.round(4).to_csv(out / "summary_by_rotation.csv", index=False)
    agreement.to_csv(out / "agreement.csv", index=False)
    curve.replace({"analysis": {"normal_score": "first_stage"}}).sort_values(["block", "split", "q", "analysis"]).to_csv(
        out / "discovery_curve.csv", index=False)                  # names of the analyses as in the other tables
    outcome.round(5).to_csv(out / "outcome_summary.csv", index=False)
    among_top.to_csv(out / "label_among_top.csv", index=False)
    notes(n, summary, agreement, curve, outcome, extra, info, out)
    (out / "readme_figures_numbers.json").write_text(json.dumps(extra, indent=1))
    print(json.dumps(extra, indent=1))
    print("written:", ", ".join(sorted(p.name for p in figures.glob("*.png"))))


if __name__ == "__main__":
    main()
