"""Report of the simulation study of Section 4: figures, complete tables of the supplement and the numbers quoted.

Reads the summaries written by the finalise step (one summary.csv per experiment R, H, G, S, K, N).

    python3 -m simulations.report_simulation_study --results <folder with R, H, G, S, K, N> --out <folder>

Writes in <out>:
    figures/ms_robustness.pdf, ms_neural.pdf (Figures 2 and 3 of the main paper), ms_typical.pdf,
    ms_contamination.pdf (experiments H and K)
    supplement_tables.tex        every cell, both nominal levels, group SLOPE and Benjamini-Hochberg
    numbers.json                 the numbers quoted in the text, each with the rule that gives it

Arms of the summaries: analytic; NS first stage; TS two-stage at the working level 0.9 q; TSq the two-stage pair at
q; PL second stage on the analytic pair; TS0 score-scale reference; oracle benchmark.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import matplotlib.transforms
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd

from simulations import report_labels as rlab
from simulations import report_signatures as rsig
from simulations import report_common as rcom
from simulations import main_designs as md
from simulations.report_common import pct, pct_se, pick

EXPERIMENTS = ("R", "H", "G", "S", "K", "N")
COLOR = dict(rlab.COLOR, TS0="#7d5ba6")
LAWS = [("weak", "(0.30, 0.10)"), ("moderate", "(0.75, 0.25)"), ("strong", "(1.25, 0.40)"), ("volatility", "(0, 0.40)"),
        ("correlated", r"(1.25, 0.40)$^\dagger$")]
LAW_TICK = ["0.30,\n0.10", "0.75,\n0.25", "1.25,\n0.40", "0,\n0.40", "1.25,\n0.40*"]
DISTANCES = (3.0, 3.5, 4.0, 4.5, 5.0, 6.0)
INNOVATION = {"gauss": "Gaussian", "t5": "$t_5$"}


def load(results):
    return {x: pd.read_csv(Path(results) / x / "summary.csv") for x in EXPERIMENTS}


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def save(fig, out, name):
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out / f"{name}.png", bbox_inches="tight", dpi=170)
    plt.close(fig)


def fig_typical(H, out):
    """Typical patients that differ: FDR and power of the first stage, the score-scale reference and the two-stage procedure."""
    rcom.style()
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), sharey="row", gridspec_kw={"width_ratios": [1.15, 1.15, 1.0]})
    arms = (("NS", "--", "s", -0.16), ("TS0", "-.", "D", 0.0), ("TS", "-", "o", 0.16))

    def draw(j, cells, x, connect):
        for arm, ls, mk, shift in arms:
            rr = [pick(H, c, arm) for c in cells]
            fdr = np.array([100 * r.FDP_mean for r in rr]); se = np.array([100 * r.FDP_mcse for r in rr])
            power = np.array([100 * r.power_mean for r in rr]); pse = np.array([100 * r.power_mcse for r in rr])
            xx = np.asarray(x, float) + (0 if connect else shift)
            line = ls if connect else "none"
            axes[0, j].errorbar(xx, fdr, yerr=1.96 * se, color=COLOR[arm], ls=line, marker=mk, ms=4.5, lw=1.6, capsize=2)
            valid = fdr - 2 * se <= 5.0
            axes[1, j].errorbar(xx, power, yerr=1.96 * pse, color=COLOR[arm], ls=line, lw=1.6, capsize=2)
            axes[1, j].scatter(xx[valid], power[valid], color=COLOR[arm], marker=mk, s=24, zorder=3)
            axes[1, j].scatter(xx[~valid], power[~valid], facecolor="white", edgecolor=COLOR[arm], marker=mk, s=24, zorder=3)
        axes[0, j].axhline(5, color=".35", ls="--", lw=1)
        axes[0, j].set_yscale("log")
        axes[0, j].set_yticks([1, 2, 5, 10, 20, 50, 100], ["1", "2", "5", "10", "20", "50", "100"])
        axes[0, j].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        axes[0, j].set_ylim(0.8, 130)
        for ax in axes[:, j]:
            ax.grid(alpha=.18)

    for j, law in enumerate(("gauss", "t5")):
        draw(j, [f"H_{law}_{name}_k5.0" for name, _ in LAWS], np.arange(len(LAWS)), connect=False)
        axes[0, j].set_title(f"{'Gaussian' if law == 'gauss' else 't5'} innovations, k = 5", loc="left")
        axes[1, j].set_xticks(np.arange(len(LAWS)), LAW_TICK)
        axes[0, j].set_xticks(np.arange(len(LAWS)), [""] * len(LAWS))
        axes[1, j].set_xlabel("SDs of the level and log-SD offsets")
        axes[1, j].set_xlim(-0.5, len(LAWS) - 0.5); axes[0, j].set_xlim(-0.5, len(LAWS) - 0.5)
    draw(2, [f"H_t5_moderate_k{k}" for k in DISTANCES], DISTANCES, connect=True)
    axes[0, 2].set_title("t5 innovations, offsets (0.75, 0.25)", loc="left")
    axes[1, 2].set_xticks(DISTANCES, [f"{k:g}" for k in DISTANCES])
    axes[0, 2].set_xticks(DISTANCES, [""] * len(DISTANCES))
    axes[1, 2].set_xlabel("Distance k of nonnull patients")
    axes[1, 0].set_ylim(-4, 104)
    axes[0, 0].set_ylabel("FDR (%), q = 0.05")
    axes[1, 0].set_ylabel("Power (%), q = 0.05")
    handles = [Line2D([0], [0], color=COLOR["NS"], ls="--", marker="s", ms=4.5, label="First stage only"),
               Line2D([0], [0], color=COLOR["TS0"], ls="-.", marker="D", ms=4.5, label="Score-scale reference"),
               Line2D([0], [0], color=COLOR["TS"], ls="-", marker="o", ms=4.5, label="Two-stage"),
               Line2D([0], [0], color=".4", marker="s", ms=5, mfc="white", ls="none", label="Power at FDR above nominal")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, columnspacing=1.4, handletextpad=.5)
    fig.tight_layout(rect=(0, .05, 1, 1))
    save(fig, out, "ms_typical")


# Letters of the figures of the main paper.  A figure is drawn about 707 points wide and included at the width of the text
# (427.6 points), like the figure of the boundary experiment, so that tick labels print at 6 points, keys at 6.7 and axis
# labels and titles at 7.3.
PAPER_LETTERS = {"font.family": "DejaVu Sans", "font.size": 12, "axes.titlesize": 12, "axes.labelsize": 12,
                 "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 11}


def fig_neural(N, out):
    """Figure of the main paper on neural population functions: the drawing of report_labels.fig_neural with the
    letters of the figures of the main paper."""
    rcom.style()
    sizes = md.TRAINING_SIZES
    with plt.rc_context(PAPER_LETTERS):
        fig, axes = plt.subplots(2, 3, figsize=(9.91, 5.74), sharex=True)
        floor = 100
        for j, regime in enumerate(md.REGIMES):
            for arm in ("analytic", "NS", "TS"):
                rr = [pick(N, f"N_{regime}_M{mt}", arm) for mt in sizes]
                fdr = np.array([100 * r.FDP_mean for r in rr])
                se = np.array([100 * r.FDP_mcse for r in rr])
                axes[0, j].errorbar(sizes, fdr, yerr=1.96 * se, color=COLOR[arm], marker="o", ms=4, lw=1.6,
                                    capsize=2, ls=":" if arm == "analytic" else "-")
                if arm != "analytic":
                    power = np.array([100 * r.power_mean for r in rr])
                    pse = np.array([100 * r.power_mcse for r in rr])
                    valid = fdr - 2 * se <= 5.0                # an FDR estimate that does not exceed the nominal level
                    axes[1, j].errorbar(sizes, power, yerr=1.96 * pse, color=COLOR[arm], lw=1.6, capsize=2,
                                        ls="-" if arm == "TS" else "--")
                    axes[1, j].scatter(np.array(sizes)[valid], power[valid], color=COLOR[arm], s=22, zorder=3)
                    axes[1, j].scatter(np.array(sizes)[~valid], power[~valid], facecolor="white",
                                       edgecolor=COLOR[arm], s=22, zorder=3)
                    floor = min(floor, float((power - 1.96 * pse).min()))
            oracle = [100 * pick(N, f"N_{regime}_M{mt}", "oracle").power_mean for mt in sizes]
            axes[1, j].plot(sizes, oracle, color=COLOR["oracle"], ls=(0, (1, 1.5)), lw=1.4)
            axes[0, j].axhline(5, color=".35", ls="--", lw=1)
            axes[0, j].set_yscale("log")
            axes[0, j].set_yticks([2, 5, 10, 20, 50], ["2", "5", "10", "20", "50"])
            axes[0, j].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            axes[0, j].set_ylim(1.5, 95)
            axes[0, j].set_title(rcom.REGIME[regime].replace("$t_5$", "t5") + " trajectories", loc="left")
            axes[1, j].set_xscale("log")
            axes[1, j].set_xticks(sizes, [str(v) for v in sizes])
            axes[1, j].minorticks_off()
            axes[1, j].set_xlabel("Training patients")
            for ax in axes[:, j]:
                ax.grid(alpha=.18)
        low = 10 * np.floor(min(floor, 80) / 10)
        for ax in axes[1]:
            ax.set_ylim(low, 100)
            ax.set_yticks(np.arange(low, 100.1, 5), [f"{v:g}" for v in np.arange(low, 100.1, 5)])
        axes[0, 0].set_ylabel("FDR (%), q = 0.05")
        axes[1, 0].set_ylabel("Power (%), q = 0.05")
        handles = [Line2D([0], [0], color=COLOR["analytic"], ls=":", marker="o", ms=4, label="Analytic"),
                   Line2D([0], [0], color=COLOR["NS"], marker="o", ms=4, label="First stage only"),
                   Line2D([0], [0], color=COLOR["TS"], marker="o", ms=4, label="Two-stage"),
                   Line2D([0], [0], color=COLOR["oracle"], ls=(0, (1, 1.5)), lw=1.4, label="Benchmark power"),
                   Line2D([0], [0], color=".4", marker="o", ms=5, mfc="white", ls="none", label="Power at FDR above nominal")]
        fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, columnspacing=1.0, handletextpad=.4,
                   borderaxespad=0.1)
        fig.tight_layout(rect=(0, .06, 1, 1), pad=0.4, h_pad=0.9, w_pad=1.0)
        # cut to what is drawn, with 2 points around it and 7 above
        drawn = fig.get_tightbbox(fig.canvas.get_renderer())
        cut = Bbox.from_extents(drawn.x0 - 2 / 72, drawn.y0 - 2 / 72, drawn.x1 + 2 / 72, drawn.y1 + 7 / 72)
        fig.savefig(out / "ms_neural.pdf", bbox_inches=cut)
        fig.savefig(out / "ms_neural.png", bbox_inches=cut, dpi=170)
        plt.close(fig)


# Rows of the figure on performance and robustness: (heading, note, [(cell, label)]).
ROBUSTNESS_ROWS = [
    ("Correct model or common error", "(10% nonnull)", [
        ("R_gauss_correct", "Gaussian, correct model"), ("R_t5", "t5 innovations"),
        ("R_skew", r"Skewed ($\chi^2_4$) innovations"), ("R_contaminated_normal", "Contaminated normal"),
        ("R_mean_bias_0.05", r"Mean network +0.05$\,\sigma$"), ("R_scale_bias_-3pct", "Scale network \u22123%"),
        ("R_t5_mean_scale_bias", "t5, both network errors"), ("R_rho_estimated", "AR(1) estimated"),
        ("R_t5_rho_estimated", "t5, AR(1) estimated"), ("R_t5_cal_30pct", "t5, 30% nonnull calibration")]),
    ("Error varies between patients", "(10% nonnull)", [
        ("R_rho_ignored", "AR(1) ignored"), ("R_patient_bias_0.5", r"Patient mean error, SD 0.5$\,n_i^{-1/2}$"),
        ("R_patient_bias_1.0", r"Patient mean error, SD $n_i^{-1/2}$")]),
    ("Typical patients differ", "(5% nonnull)", [
        (f"H_{law}_{bulk}_k5.0", f"{'Gaussian' if law == 'gauss' else 't5'}, offset SDs {sds}")
        for law in ("gauss", "t5")
        for bulk, sds in (("weak", "(0.30, 0.10)"), ("moderate", "(0.75, 0.25)"), ("strong", "(1.25, 0.40)"),
                          ("volatility", "(0, 0.40)"), ("correlated", "(1.25, 0.40), corr. \u22120.4"))]),
    ("All patients null", "", [
        ("R_gauss_all_null", "Gaussian"), ("R_t5_all_null", "t5"),
        ("H_gauss_moderate_nobody_atypical", "Gaussian, offset SDs (0.75, 0.25)"),
        ("H_t5_moderate_nobody_atypical", "t5, offset SDs (0.75, 0.25)")]),
]


def fig_robustness(R, H, out):
    """Figure of the main paper on performance and robustness: FDR and power of group SLOPE at q = 0.05 in every setting of
    experiment R and in twelve cells of experiment H (the ten laws of typical offsets at five standard deviations and the two
    cells without nonnull patients).  With all patients null the FDR is the probability of any discovery.  Power is drawn for
    the first stage and the two-stage procedure in experiment R, with the benchmark as a tick, and for the two-stage
    procedure in experiment H; a power marker is open when the FDR estimate exceeds the nominal level."""
    rcom.style()
    marks = {"analytic": ("D", 30), "NS": ("s", 34), "TS0": ("^", 36), "TS": ("o", 38)}
    with plt.rc_context(PAPER_LETTERS):
        rows, y, heads = [], 0.0, []
        for heading, note, cells in ROBUSTNESS_ROWS:
            heads.append((y, heading, note))
            y += 1.0
            for cell, label in cells:
                rows.append((y, cell, label))
                y += 1.0
            y += 0.45
        fig = plt.figure(figsize=(10.0, 7.5))
        left = fig.add_axes([0.366, 0.112, 0.486, 0.878])
        right = fig.add_axes([0.870, 0.112, 0.122, 0.878], sharey=left)
        for yy, cell, label in rows:
            data = R if cell.startswith("R_") else H
            arms = ("analytic", "NS", "TS") if cell.startswith("R_") else ("NS", "TS0", "TS")
            null = "null" in cell or "nobody" in cell
            for k, arm in enumerate(arms):
                r = pick(data, cell, arm)
                fdr, se = 100 * (r.any_false_mean if null else r.FDP_mean), 100 * (r.any_false_mcse if null else r.FDP_mcse)
                marker, size = marks[arm]
                left.scatter(fdr, yy + 0.2 * (1 - k), marker=marker, s=size, color=COLOR[arm], zorder=3, linewidths=0)
                if null or arm in ("analytic", "TS0") or (arm == "NS" and cell.startswith("H_")):
                    continue
                above = fdr - 2 * se > 5.0               # an FDR estimate that exceeds the nominal level
                right.scatter(100 * r.power_mean, yy + 0.2 * (1 - k), marker=marker, s=size + 6, zorder=3,
                              facecolor="white" if above else COLOR[arm], edgecolor=COLOR[arm], linewidths=1.6 if above else 0)
            if cell.startswith("R_") and not null:
                right.plot([100 * pick(R, cell, "oracle").power_mean] * 2, [yy - 0.36, yy + 0.36], color=COLOR["oracle"], lw=1.8,
                           zorder=2)
        left.axvline(5, color=".25", ls="--", lw=1.2, zorder=1)
        left.set_xscale("log")
        left.set_xlim(1.0, 112)
        left.set_xticks([5, 10, 20, 50, 100], ["5", "10", "20", "50", "100"])
        left.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        left.set_xlabel("FDR (%), q = 0.05")
        right.set_xlim(88.7, 101.0)
        right.set_xticks([90, 95, 100], ["90", "95", "100"])
        right.set_xlabel("Power (%)")
        left.set_ylim(y - 0.9, -0.6)
        left.set_yticks([yy for yy, _, _ in rows], [label for _, _, label in rows])
        left.tick_params(axis="y", length=0, labelsize=11)
        right.tick_params(axis="y", length=0, labelleft=False)
        for ax in (left, right):
            ax.grid(False)
            ax.grid(axis="x", color=".85", lw=0.8)
            ax.set_axisbelow(True)
            for yy, _, _ in rows:
                ax.axhline(yy, color=".9", lw=0.7, zorder=0)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        for yy, heading, note in heads:
            head = fig.text(0.004, 0.0, heading, fontweight="bold", fontsize=11, va="center", ha="left",
                            transform=matplotlib.transforms.blended_transform_factory(fig.transFigure, left.transData))
            head.set_y(yy)
            if note:
                fig.canvas.draw()
                end = head.get_window_extent().x1 / fig.bbox.width
                fig.text(end + 0.008, yy, note, fontsize=11, va="center", ha="left",
                         transform=matplotlib.transforms.blended_transform_factory(fig.transFigure, left.transData))
        handles = [Line2D([0], [0], color=COLOR["analytic"], marker="D", ms=5.5, ls="none", label="Analytic"),
                   Line2D([0], [0], color=COLOR["NS"], marker="s", ms=6, ls="none", label="First stage only"),
                   Line2D([0], [0], color=COLOR["TS0"], marker="^", ms=6.5, ls="none", label="Score-scale reference"),
                   Line2D([0], [0], color=COLOR["TS"], marker="o", ms=6.5, ls="none", label="Two-stage"),
                   Line2D([0], [0], color=COLOR["oracle"], marker="|", ms=13, mew=1.8, ls="none", label="Benchmark power"),
                   Line2D([0], [0], color=".4", marker="s", ms=6, mfc="white", mew=1.4, ls="none", label="Power at FDR above nominal")]
        key = fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, columnspacing=0.9, handletextpad=.15,
                         borderaxespad=0.1, bbox_to_anchor=(0.5, 0.0), handlelength=1.3)
        fig.canvas.draw()
        assert key.get_window_extent().x0 >= 0 and key.get_window_extent().x1 <= fig.bbox.x1, "the key is wider than the figure"
        drawn = fig.get_tightbbox(fig.canvas.get_renderer())
        cut = Bbox.from_extents(drawn.x0 - 2 / 72, drawn.y0 - 2 / 72, drawn.x1 + 2 / 72, drawn.y1 + 7 / 72)
        fig.savefig(out / "ms_robustness.pdf", bbox_inches=cut)
        fig.savefig(out / "ms_robustness.png", bbox_inches=cut, dpi=170)
        plt.close(fig)


def figures(data, out):
    out.mkdir(parents=True, exist_ok=True)
    fig_robustness(data["R"], data["H"], out)
    fig_typical(data["H"], out)
    fig_neural(data["N"], out)
    # the figure on contamination is that of report_labels, drawn from these summaries
    keep = rcom.ROOT
    try:
        rcom.ROOT = out.parent                      # rcom.save writes to ROOT / "figures"
        rlab.fig_contamination(data["K"])
    finally:
        rcom.ROOT = keep


# ---------------------------------------------------------------------------
# Complete tables of the supplement
# ---------------------------------------------------------------------------

def _blocks(df, cell, q):
    oracle = pick(df, cell, "oracle", q=q)
    return rlab._trio(df, cell, "NS", q) + rlab._trio(df, cell, "TS", q) + [pct(oracle), pct(oracle, "power")]


def h_label(cell):
    if cell.startswith("H_app"):
        tail = cell[len("H_app_"):]
        return ["$t_5$*", "(2.9, 0.42)", "none" if tail == "nobody_atypical" else tail[1:].rstrip("0").rstrip(".")]
    _, law, name, tail = cell.split("_", 3)
    return [INNOVATION[law], dict(LAWS)[name], "none" if tail == "nobody_atypical" else f"{float(tail[1:]):g}"]


def h_rows(H, q):
    order = ([f"H_{law}_{name}_k5.0" for law in ("gauss", "t5") for name, _ in LAWS]
             + [f"H_{law}_moderate_k{k}" for law in ("gauss", "t5") for k in DISTANCES if k != 5.0]
             + [f"H_{law}_moderate_nobody_atypical" for law in ("gauss", "t5")]
             + ["H_app_k4.0", "H_app_k6.0", "H_app_nobody_atypical"])
    assert sorted(order) == sorted(H.cell.unique())
    rows = []
    for cell in order:
        null = cell.endswith("nobody_atypical")
        assert int(pick(H, cell, "TS", q=q).n_replicates) == (1000 if null else 200)
        row = h_label(cell) + [pct(pick(H, cell, "NS", q=q))]
        for arm in ("TS0", "TS"):
            gs, bh = pick(H, cell, arm, "GS", q), pick(H, cell, arm, "BH", q)
            row += [pct_se(gs), pct(bh)] + (["--", "--"] if null else [pct(gs, "power_level"), pct(gs, "power_volatility")])
        row.insert(len(row) - 4, pct(pick(H, cell, "TSq", q=q)))
        rows.append(row)
    return rows


def h_table(H, q):
    tag = int(100 * q)
    head = (r" &  &  &  & \multicolumn{4}{c}{Score-scale reference} &  & \multicolumn{4}{c}{Two-stage}\\" + "\n"
            + r"\cmidrule(lr){5-8}\cmidrule(lr){10-13}" + "\n"
            + r"Innovations & Offsets & $k$ & NS & GS FDR & BH & Level & Vol. & TS$_q$ & GS FDR & BH & Level & Vol.\\")
    caption = (f"Main study, typical patients that differ (experiment H), $q={q:.2f}$. Offsets: standard deviations of the level "
               r"and log standard-deviation offsets of every patient, independent except in the rows marked $\dagger$, where their correlation is $-0.4$; $k$: distance of the 5\% nonnull "
               r"patients from the centre of that law, in its standard deviations (none: no nonnull patient, where the FDR is the "
               r"probability of any selection). NS is the GS FDR of the first stage and TS$_q$ that of the two-stage pair at the "
               r"level $q$, without the margin. GS FDR is given with its Monte Carlo standard error; the column BH is the FDR under "
               r"BH selection; Level and Vol.\ are the percentages of nonnull patients with a level and with a "
               r"volatility offset that GS selects. Series have 100 to 400 epochs and AR(1) coefficient 0.3, except in the "
               r"rows marked with an asterisk, which have one series length, 144 epochs, and coefficient 0.83. Rows have 200 "
               r"repetitions, and those without nonnull patients 1000.")
    return "\n".join([
        r"\begingroup\setstretch{1.1}\footnotesize\setlength{\tabcolsep}{2.5pt}",
        r"\begin{longtable}{@{}lllrrrrrrrrrr@{}}",
        r"\caption{" + caption + r"}\label{tab:ms-typical-" + str(tag) + r"}\\",
        r"\toprule", head, r"\midrule\endfirsthead",
        r"\multicolumn{13}{l}{\textit{Continued}}\\", r"\toprule", head, r"\midrule\endhead", r"\bottomrule\endfoot",
        *[" & ".join(map(str, r)) + r"\\" for r in h_rows(H, q)], r"\end{longtable}\endgroup", ""])


def supplement_tables(data):
    R, H, G, S, K, N = [data[x] for x in EXPERIMENTS]
    five = {x: data[x] for x in ("R", "G", "S", "K", "N")}
    NOTE = (r" GS FDR is given with its Monte Carlo standard error; BH FDR and GS power (\%) follow. Benchmark is "
            r"GS on the exact pair. BH power differs from GS power by at most " + f"{rlab.power_gap(five):.1f}"
            + r" percentage points in any cell and is in the result files.")
    TQ = r" TS$_q$ is the GS FDR of the two-stage pair at the level $q$, without the margin."
    out = []
    for q in (.05, .10):
        tag = int(100 * q)
        rows = [[rlab.ROBUST_SUPP[key], pct(pick(R, rlab.rid(key), "analytic", q=q)), pct(pick(R, rlab.rid(key), "PL", q=q)),
                 pct(pick(R, rlab.rid(key), "TSq", q=q))] + _blocks(R, rlab.rid(key), q) for key, _ in rlab.ROBUST]
        out.append(rlab._complete(
            f"Main study, performance and robustness, $q={q:.2f}$: signal strength $r=2$, 500 repetitions, all-null "
            r"cells 2000. A is the GS FDR of analytic calibration and PL that of the second stage applied to the "
            r"analytic pair." + TQ + NOTE, f"tab:ms-robustness-{tag}", ["Setting"], rows, ["A", "PL", "TS$_q$"], width="2.15cm").replace(r"\setlength{\tabcolsep}{2.5pt}", r"\setlength{\tabcolsep}{2.1pt}"))
        rows = []
        for name in md.STRENGTH_CONDITIONS:
            for r in md.STRENGTHS:
                cid = f"G_{name}_r{r}"
                rows.append([rlab.STRENGTH_SUPP[name] if r == md.STRENGTHS[0] else "", rlab.strength(r),
                             pct(pick(G, cid, "analytic", q=q)), pct(pick(G, cid, "TSq", q=q))] + _blocks(G, cid, q))
        out.append(rlab._complete(
            f"Main study, signal strength, $q={q:.2f}$: 500 repetitions per row; A and TS$_q$ as in "
            r"Table~\ref{tab:ms-robustness-5}; the patient-specific mean error has standard deviation $n_i^{-1/2}$." + NOTE,
            f"tab:ms-strength-{tag}", ["Condition", "$r$"], rows, ["A", "TS$_q$"], width="2.3cm"))
        rows = []
        for name in md.SIZE_CONDITIONS:
            for m, n_cal in md.SIZES:
                cid = f"S_{name}_m{m}_N{n_cal}"
                rows.append([rlab.STRENGTH_SUPP[name] if (m, n_cal) == md.SIZES[0] else "", m, n_cal,
                             pct(pick(S, cid, "analytic", q=q)), pct(pick(S, cid, "TSq", q=q))] + _blocks(S, cid, q))
        out.append(rlab._complete(
            f"Main study, cohort sizes, $q={q:.2f}$: signal strength $r=2$, 500 repetitions per row; A and TS$_q$ as in "
            r"Table~\ref{tab:ms-robustness-5}; the patient-specific mean error has standard deviation $n_i^{-1/2}$." + NOTE,
            f"tab:ms-sizes-{tag}", ["Condition", "$m$", "$N$"], rows, ["A", "TS$_q$"], width="1.7cm").replace(r"\setlength{\tabcolsep}{2.5pt}", r"\setlength{\tabcolsep}{1.9pt}"))
        rows = [["Clean", "", pct(pick(K, "K_clean", "TSq", q=q))] + _blocks(K, "K_clean", q)]
        for pattern in md.PATTERNS:
            for fraction in md.FRACTIONS:
                cid = f"K_{pattern}_f{fraction}"
                rows.append([rlab.PATTERN_SHORT[pattern], f"{100 * fraction:g}", pct(pick(K, cid, "TSq", q=q))] + _blocks(K, cid, q))
        out.append(rlab._complete(
            f"Main study, contamination of the calibration cohort, $q={q:.2f}$: $t_5$ innovations, signal strength "
            r"$r=2$, 500 repetitions per row. Patterns: M mixed departures with balanced signs; L level shifts, V "
            r"volatility and J joint departures with 90\% positive signs. The second column is the percentage of "
            r"nonnull calibration patients; TS$_q$ as in Table~\ref{tab:ms-robustness-5}." + NOTE,
            f"tab:ms-contamination-{tag}", ["Pattern", "\\%"], rows, ["TS$_q$"]))
        rows = []
        for regime in md.REGIMES:
            for mt in md.TRAINING_SIZES:
                cid = f"N_{regime}_M{mt}"
                rows.append([regime, mt, pct(pick(N, cid, "analytic", q=q)), pct(pick(N, cid, "PL", q=q)),
                             pct(pick(N, cid, "TSq", q=q))] + _blocks(N, cid, q))
        out.append(rlab._complete(
            f"Main study, SiLU training sizes, $q={q:.2f}$: signal strength $r=2$, " + rcom.reps_phrase(N)
            + r" independent fits per cell. G Gaussian short, GL Gaussian long, T short $t_5$ trajectories; A, "
            r"PL and TS$_q$ as in Table~\ref{tab:ms-robustness-5}." + NOTE, f"tab:ms-neural-{tag}",
            ["Setting", r"$M_{\rm tr}$"], rows, ["A", "PL", "TS$_q$"]).replace(r"\setlength{\tabcolsep}{2.5pt}", r"\setlength{\tabcolsep}{1.9pt}"))
        out.append(h_table(H, q))
    # fitted law of offsets after learning
    rows = []
    for regime in md.REGIMES:
        for mt in md.TRAINING_SIZES:
            r = pick(N, f"N_{regime}_M{mt}", "TS")
            rows.append([regime, mt, f"{100 * r.stage2_integrated_a_mean:.0f}", f"{100 * r.stage2_integrated_c_mean:.0f}",
                         f"{r.stage2_tau_a_mean:.2f} ({r.stage2_tau_a_mcse:.2f})", f"{r.stage2_tau_c_mean:.2f} ({r.stage2_tau_c_mcse:.2f})",
                         f"{r.stage2_final_s_a_mean:.2f} ({r.stage2_final_s_a_mcse:.2f})", f"{r.stage2_final_s_c_mean:.2f} ({r.stage2_final_s_c_mcse:.2f})"])
    out.append(rsig.longtable(
        r"Main study, the second stage after SiLU learning: percentage of fits in which the law of offsets was given a spread in "
        r"the level and in the log standard deviation, mean (MCSE) of the fitted spreads, in units of the sampling error of a "
        r"series of median length (level) and of the median patient (log standard deviation), and mean (MCSE) of the scales of "
        r"the final standardisation.",
        ["Setting", r"$M_{\rm tr}$", r"Level, \%", r"Log SD, \%", "Level spread", "Log-SD spread",
         r"$\widetilde s_a$", r"$\widetilde s_c$"], rows, "rrrrrrrr", "tab:ms-reference"))
    return "\n".join(t.replace(r"\clearpage" + "\n", "", 1) for t in out)


# ---------------------------------------------------------------------------
# Numbers quoted in the text
# ---------------------------------------------------------------------------

def rnd(x, digits=1):
    """Rounded as the tables print it."""
    return float(f"{x:.{digits}f}")


def span(rows, field="FDP", digits=1):
    v = [100 * r[field + "_mean"] for r in rows]
    return [rnd(min(v), digits), rnd(max(v), digits)]


def numbers(data):
    R, H, G, S, K, N = [data[x] for x in EXPERIMENTS]
    n = {}
    first10 = [rlab.rid(k) for k in rlab.FIRST_STAGE_VALID]
    last3 = [rlab.rid(k) for k in ("rho_ignored", "patient_bias_0.5", "patient_bias_1.0")]
    sig13 = first10 + last3
    P = lambda df, c, a, **kw: pick(df, c, a, **kw)
    n["R"] = {
        "analytic_three_laws": [rnd(100 * P(R, rlab.rid(k), "analytic").FDP_mean, 1) for k in ("t5", "skew", "contaminated_normal")],
        "analytic_mean_error": rnd(100 * P(R, "R_mean_bias_0.05", "analytic").FDP_mean, 1),
        "analytic_scale_error": rnd(100 * P(R, "R_scale_bias_-3pct", "analytic").FDP_mean, 1),
        "first_stage_ten": span([P(R, c, "NS") for c in first10]), "first_stage_three": [rnd(100 * P(R, c, "NS").FDP_mean, 1) for c in last3],
        "two_stage_thirteen": span([P(R, c, "TS") for c in sig13]),
        "two_stage_exceeds": int(sum(P(R, c, "TS").FDP_mean - 2 * P(R, c, "TS").FDP_mcse > .05 for c in sig13)),
        "power_gap_first_vs_two_stage_ten": rnd(max(abs(100 * (P(R, c, "NS").power_mean - P(R, c, "TS").power_mean)) for c in first10), 1),
        "power_gap_benchmark_ten": rnd(max(100 * (P(R, c, "oracle").power_mean - P(R, c, "TS").power_mean) for c in first10), 1),
        "two_stage_power_three": [rnd(100 * P(R, c, "TS").power_mean, 1) for c in last3],
        "benchmark_power_three": [rnd(100 * P(R, c, "oracle").power_mean, 1) for c in last3],
        "all_null_two_stage": [[rnd(100 * P(R, c, "TS").any_false_mean, 1), rnd(100 * P(R, c, "TS").any_false_mcse, 1)] for c in ("R_gauss_all_null", "R_t5_all_null")],
        "all_null_two_stage_at_q": [rnd(100 * P(R, c, "TSq").any_false_mean, 1) for c in ("R_gauss_all_null", "R_t5_all_null")],
        "all_null_first_stage": [rnd(100 * P(R, c, "NS").any_false_mean, 1) for c in ("R_gauss_all_null", "R_t5_all_null")],
        "second_stage_alone_t5": rnd(100 * P(R, "R_t5", "PL").FDP_mean, 1)}
    regimes, sizes = md.REGIMES, md.TRAINING_SIZES
    cells = [f"N_{g}_M{m}" for g in regimes for m in sizes]
    n["N"] = {"fits": rcom.reps_phrase(N),
              "first_stage_exceeds": int(sum(P(N, c, "NS").FDP_mean - 2 * P(N, c, "NS").FDP_mcse > .05 for c in cells)),
              "first_stage_100_to_1600": {g: [rnd(100 * P(N, f"N_{g}_M{m}", "NS").FDP_mean, 1) for m in (100, 1600)] for g in regimes},
              "two_stage_5": span([P(N, c, "TS") for c in cells]), "two_stage_10": span([P(N, c, "TS", q=.10) for c in cells]),
              "two_stage_exceeds": [int(sum(P(N, c, "TS", q=q).FDP_mean - 2 * P(N, c, "TS", q=q).FDP_mcse > q for c in cells)) for q in (.05, .10)],
              "two_stage_power_100": span([P(N, f"N_{g}_M100", "TS") for g in regimes], "power"),
              "two_stage_power_1600": span([P(N, f"N_{g}_M1600", "TS") for g in regimes], "power"),
              "power_gap_benchmark_1600": rnd(max(100 * (P(N, f"N_{g}_M1600", "oracle").power_mean - P(N, f"N_{g}_M1600", "TS").power_mean) for g in regimes), 1)}
    gc = lambda name, r: f"G_{name}_r{r}"
    allG = [gc(a, r) for a in md.STRENGTH_CONDITIONS for r in md.STRENGTHS]
    valid, fail = ("gauss_correct", "t5"), ("rho_ignored", "patient_bias_1.0")
    n["G"] = {"first_stage_fail": {a: span([P(G, gc(a, r), "NS") for r in md.STRENGTHS]) for a in fail},
              "first_stage_valid": span([P(G, gc(a, r), "NS") for a in valid for r in md.STRENGTHS]),
              "two_stage_max": rnd(max(100 * P(G, c, "TS").FDP_mean for c in allG), 1),
              "two_stage_exceeds": int(sum(P(G, c, "TS").FDP_mean - 2 * P(G, c, "TS").FDP_mcse > .05 for c in allG)),
              "two_stage_weak": span([P(G, gc(a, r), "TS") for a in md.STRENGTH_CONDITIONS for r in (0.5, 1.0)]),
              "power_loss_weak": [rnd(v, 1) for v in (lambda d: (min(d), max(d)))([100 * (P(G, gc(a, r), "NS").power_mean - P(G, gc(a, r), "TS").power_mean) for a in valid for r in (0.5, 1.0)])],
              "gauss_power": {str(r): [rnd(100 * P(G, gc("gauss_correct", r), arm).power_mean, 1) for arm in ("TS", "NS")] for r in (0.5, 1.0)},
              "power_loss_1.5": [rnd(100 * (P(G, gc(a, 1.5), "NS").power_mean - P(G, gc(a, 1.5), "TS").power_mean), 1) for a in valid],
              "power_loss_from_2": rnd(max(100 * (P(G, gc(a, r), "NS").power_mean - P(G, gc(a, r), "TS").power_mean) for a in valid for r in (2.0, 2.5, 3.0)), 1),
              "benchmark_gap_from_2": rnd(max(100 * (P(G, gc(a, r), "oracle").power_mean - P(G, gc(a, r), "TS").power_mean) for a in valid for r in (2.0, 2.5, 3.0)), 1),
              "power_r1_fail": {a: [rnd(100 * P(G, gc(a, 1.0), arm).power_mean, 1) for arm in ("TS", "oracle")] for a in fail}}
    sc = [f"S_{a}_m{m}_N{k}" for a in md.SIZE_CONDITIONS for m, k in md.SIZES]
    n["S"] = {"two_stage": span([P(S, c, "TS") for c in sc]), "two_stage_power": span([P(S, c, "TS") for c in sc], "power"),
              "first_stage_fail": {a: span([P(S, f"S_{a}_m{m}_N{k}", "NS") for m, k in md.SIZES]) for a in fail},
              "benchmark_gauss": [rnd(100 * P(S, f"S_gauss_correct_m{m}_N{k}", "oracle").power_mean, 1) for m, k in (md.SIZES[0], md.SIZES[-1])]}
    kc = ["K_clean"] + [f"K_{p}_f{f}" for p in md.PATTERNS for f in md.FRACTIONS]
    n["K"] = {"first_stage_mixed": span([P(K, f"K_mixed_balanced_f{f}", "NS") for f in md.FRACTIONS]),
              "first_stage_30": {p: rnd(100 * P(K, f"K_{p}_f0.3", "NS").FDP_mean, 1) for p in ("level_positive", "scale_positive", "both_positive")},
              "two_stage": span([P(K, c, "TS") for c in kc]), "two_stage_power": span([P(K, c, "TS") for c in kc], "power"),
              "benchmark_gap": rnd(max(100 * (P(K, c, "oracle").power_mean - P(K, c, "TS").power_mean) for c in kc), 1)}
    k5 = [f"H_{law}_{name}_k5.0" for law in ("gauss", "t5") for name, _ in LAWS]
    grad = lambda law: [f"H_{law}_moderate_k{k}" for k in (3.0, 3.5, 4.0, 4.5)]
    sig = [c for c in H.cell.unique() if not c.endswith("nobody_atypical")]
    n["H"] = {"first_stage_k5": span([P(H, c, "NS") for c in k5]), "score_scale_k5": span([P(H, c, "TS0") for c in k5]),
              "score_scale_power_k5": span([P(H, c, "TS0") for c in k5], "power"), "two_stage_k5": span([P(H, c, "TS") for c in k5]),
              "two_stage_power_k5": sorted(rnd(100 * P(H, c, "TS").power_mean, 1) for c in k5),
              "two_stage_power_weak": [rnd(100 * P(H, f"H_{law}_weak_k5.0", "TS").power_mean, 1) for law in ("gauss", "t5")],
              "gradient_power": {law: [rnd(100 * P(H, c, "TS").power_mean, 1) for c in grad(law)] for law in ("gauss", "t5")},
              "gradient_fdr": span([P(H, c, "TS") for law in ("gauss", "t5") for c in grad(law)]),
              "two_stage_all_signal_cells": span([P(H, c, "TS") for c in sig]),
              "two_stage_exceeds": int(sum(P(H, c, "TS").FDP_mean - 2 * P(H, c, "TS").FDP_mcse > .05 for c in sig)),
              "nobody": {law: {arm: [rnd(100 * P(H, f"H_{law}_moderate_nobody_atypical", arm).any_false_mean, 1),
                                     rnd(100 * P(H, f"H_{law}_moderate_nobody_atypical", arm).any_false_mcse, 1)] for arm in ("TS", "TSq", "TS0", "NS")}
                         for law in ("gauss", "t5")},
              "equal_lengths": {c: {arm: {"fdr": rnd(100 * P(H, c, arm).FDP_mean, 1), "power": rnd(100 * P(H, c, arm).power_mean, 1),
                                          "power_level": rnd(100 * P(H, c, arm).power_level_mean, 1),
                                          "power_volatility": rnd(100 * P(H, c, arm).power_volatility_mean, 1)} for arm in ("TS0", "TS", "NS")}
                                for c in ("H_app_k4.0", "H_app_k6.0")},
              "equal_lengths_nobody": {arm: [rnd(100 * P(H, "H_app_nobody_atypical", arm).any_false_mean, 1),
                                            rnd(100 * P(H, "H_app_nobody_atypical", arm).any_false_mcse, 1)] for arm in ("TS", "TSq", "TS0", "NS")}}
    # all cells: two-stage against the nominal level, and group SLOPE against Benjamini-Hochberg
    every, gap = [], []
    for x, df in data.items():
        for cell in df.cell.unique():
            for q in (.05, .10):
                r = P(df, cell, "TS", q=q)
                null = r.true_alternatives_mean == 0 if "true_alternatives_mean" in r else False
                value, se = (r.any_false_mean, r.any_false_mcse) if null else (r.FDP_mean, r.FDP_mcse)
                every.append({"experiment": x, "cell": cell, "q": q, "estimate": 100 * value, "se": 100 * se, "exceeds": bool(value - 2 * se > q),
                              "at_q": 100 * (P(df, cell, "TSq", q=q).any_false_mean if null else P(df, cell, "TSq", q=q).FDP_mean)})
                if x != "H":
                    gap.append(abs(100 * (r.FDP_mean - pick(df, cell, "TS", "BH", q).FDP_mean)))
    E = pd.DataFrame(every)
    five = E[E.q == .05]
    n["all"] = {"cells": int(five.cell.nunique()), "cells_by_experiment": five.groupby("experiment").cell.nunique().to_dict(),
                "two_stage_exceeds_5": int(five.exceeds.sum()), "two_stage_exceeds_10": int(E[E.q == .10].exceeds.sum()),
                "two_stage_above_5": int((five.estimate > 5.0).sum()), "two_stage_largest_5": five.sort_values("estimate").tail(2)[["cell", "estimate", "se"]].round(2).to_dict("records"),
                "two_stage_largest_10": rnd(float(E[E.q == .10].estimate.max()), 1),
                "at_q_above_5": int((five.at_q > 5.0).sum()), "at_q_largest_5": rnd(float(five.at_q.max()), 2),
                "gs_bh_gap": rnd(max(gap), 2),
                "cell_repetitions": int(sum(int(P(df, c, "TS").n_replicates) for df in data.values() for c in df.cell.unique()))}
    return n


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data = load(a.results)
    figures(data, out / "figures")
    (out / "supplement_tables.tex").write_text(supplement_tables(data))
    n = numbers(data)
    (out / "numbers.json").write_text(json.dumps(n, indent=1))
    print(json.dumps(n, indent=1))


if __name__ == "__main__":
    main()
