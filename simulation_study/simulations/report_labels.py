"""Labels of the settings, complete-table helper and the contamination figure of the main study, used by
report_simulation_study.py."""
from __future__ import annotations


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D
import numpy as np

from simulations import report_common as rcom
from simulations import main_designs as md
from simulations.report_common import pct, pct_se, pick

COLOR = dict(rcom.COLOR, oracle="#3a3a38")
ROBUST = [
    ("gauss_correct", "Gaussian, correct model"), ("t5", "$t_5$ innovations"),
    ("skew", r"Skewed ($\chi^2_4$) innovations"), ("contaminated_normal", "Contaminated normal"),
    ("mean_bias_0.05", r"Mean network $+0.05\sigma$"), ("scale_bias_-3pct", r"Scale network $-3\%$"),
    ("t5_mean_scale_bias", "$t_5$ and both network errors"), ("rho_estimated", "AR(1) estimated"),
    ("t5_rho_estimated", "$t_5$, AR(1) estimated"), ("t5_cal_30pct", r"$t_5$, 30\% nonnull calibration"),
    ("rho_ignored", "AR(1) ignored"), ("patient_bias_0.5", r"Patient-specific mean error, SD $0.5n_i^{-1/2}$"),
    ("patient_bias_1.0", r"Patient-specific mean error, SD $n_i^{-1/2}$"),
    ("gauss_all_null", "Gaussian, all null"), ("t5_all_null", "$t_5$, all null")]
FIRST_STAGE_VALID = [k for k, _ in ROBUST[:10]]            # rows in which the first stage has what it needs
PATTERN_LABEL = {"mixed_balanced": "Mixed departures, balanced signs", "level_positive": "Level shifts, 90% positive",
                 "scale_positive": "Volatility, 90% increased", "both_positive": "Joint departures, 90% positive"}
PATTERN_SHORT = {"mixed_balanced": "M", "level_positive": "L", "scale_positive": "V", "both_positive": "J"}
# shorter labels for the complete tables of the supplement, which have eleven columns
ROBUST_SUPP = dict(ROBUST, **{"t5_mean_scale_bias": "$t_5$, both network errors", "t5_cal_30pct": r"$t_5$, 30\% nonnull calib.",
                              "patient_bias_0.5": r"Patient mean error, SD $0.5n_i^{-1/2}$",
                              "patient_bias_1.0": r"Patient mean error, SD $n_i^{-1/2}$"})
STRENGTH_SUPP = {"gauss_correct": "Gaussian, correct", "t5": "$t_5$", "rho_ignored": "AR(1) ignored",
                 "patient_bias_1.0": "Patient mean error"}


def rid(key):
    return "R_" + key


def strength(r):
    return f"{r:g}"


# ---------------------------------------------------------------------------
# Main tables
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Main figures
# ---------------------------------------------------------------------------


def fig_contamination(K):
    rcom.style()
    fig, axes = plt.subplots(2, 4, figsize=(11.4, 5.8), sharex=True, sharey="row")
    doses = (0,) + md.FRACTIONS
    x = np.array([100 * f for f in doses])
    top, floor = 0, 100
    for j, pattern in enumerate(md.PATTERNS):
        ids = ["K_clean"] + [f"K_{pattern}_f{f}" for f in md.FRACTIONS]
        for arm, ls, mk in (("NS", "--", "s"), ("TS", "-", "o")):
            rr = [pick(K, cid, arm) for cid in ids]
            fdr = np.array([100 * r.FDP_mean for r in rr])
            se = np.array([100 * r.FDP_mcse for r in rr])
            power = np.array([100 * r.power_mean for r in rr])
            pse = np.array([100 * r.power_mcse for r in rr])
            axes[0, j].errorbar(x, fdr, yerr=1.96 * se, color=COLOR[arm], ls=ls, marker=mk, ms=4, lw=1.6, capsize=2)
            valid = fdr - 2 * se <= 5.0                    # FDR minus two standard errors above the nominal level
            axes[1, j].errorbar(x, power, yerr=1.96 * pse, color=COLOR[arm], ls=ls, lw=1.6, capsize=2)
            axes[1, j].scatter(x[valid], power[valid], color=COLOR[arm], marker=mk, s=22, zorder=3)
            axes[1, j].scatter(x[~valid], power[~valid], facecolor="white", edgecolor=COLOR[arm], marker=mk, s=22, zorder=3)
            top = max(top, float((fdr + 1.96 * se).max()))
            floor = min(floor, float((power - 1.96 * pse).min()))
        oracle = [100 * pick(K, cid, "oracle").power_mean for cid in ids]
        axes[1, j].plot(x, oracle, color=COLOR["oracle"], ls=(0, (1, 1.5)), lw=1.4)
        axes[0, j].axhline(5, color=".35", ls="--", lw=1)
        axes[0, j].set_title(PATTERN_LABEL[pattern], loc="left", fontsize=10)
        axes[1, j].set_xticks(x, [f"{v:g}" for v in x])
        axes[1, j].set_xlabel("Nonnull calibration patients (%)")
        for ax in axes[:, j]:
            ax.grid(alpha=.18)
    axes[0, 0].set_ylim(0, 2 * np.ceil((top + .3) / 2))
    low = 5 * np.floor((floor - 1) / 5)
    axes[1, 0].set_ylim(low, 100)
    axes[1, 0].set_yticks(np.arange(low, 100.1, 5), [f"{v:g}" for v in np.arange(low, 100.1, 5)])
    axes[0, 0].set_ylabel("FDR (%), q = 0.05")
    axes[1, 0].set_ylabel("Power (%), q = 0.05")
    handles = [Line2D([0], [0], color=COLOR["NS"], ls="--", marker="s", ms=4, label="First stage only"),
               Line2D([0], [0], color=COLOR["TS"], ls="-", marker="o", ms=4, label="Two-stage"),
               Line2D([0], [0], color=COLOR["oracle"], ls=(0, (1, 1.5)), lw=1.4, label="Benchmark power"),
               Line2D([0], [0], color=".4", marker="s", ms=5, mfc="white", ls="none", label="Power at FDR above nominal")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, columnspacing=1.4, handletextpad=.5)
    fig.tight_layout(rect=(0, .06, 1, 1))
    rcom.save(fig, "ms_contamination")


# ---------------------------------------------------------------------------
# Complete tables of the supplement
# ---------------------------------------------------------------------------

def _trio(df, cell, arm, q):
    gs, bh = pick(df, cell, arm, "GS", q), pick(df, cell, arm, "BH", q)
    return [pct_se(gs), pct(bh), pct(gs, "power")]


def _complete(caption, label, first, rows, lead, width=None):
    """Longtable with one row per cell: leading columns, then NS, TS and benchmark blocks.

    ``width`` sets the first column as a ragged paragraph column of that width, for long row labels."""
    k = len(first) + len(lead)
    head = (" & " * (len(first) - 1) + "".join(" & " for _ in lead)
            + r" & \multicolumn{3}{c}{First stage only} & \multicolumn{3}{c}{Two-stage} & \multicolumn{2}{c}{Benchmark}\\" + "\n"
            + r"\cmidrule(lr){%d-%d}\cmidrule(lr){%d-%d}\cmidrule(lr){%d-%d}" % (k + 1, k + 3, k + 4, k + 6, k + 7, k + 8) + "\n"
            + " & ".join(first + lead + ["GS FDR", "BH FDR", "Power"] * 2 + ["GS FDR", "Power"]) + r"\\")
    spec = "l" * len(first) + "r" * (len(lead) + 8)
    if width:
        spec = r">{\raggedright\arraybackslash}p{" + width + "}" + spec[1:]
    return "\n".join([
        r"\begingroup\setstretch{1.1}\footnotesize\setlength{\tabcolsep}{2.5pt}",
        r"\begin{longtable}{@{}" + spec + r"@{}}",
        r"\caption{" + caption + r"}\label{" + label + r"}\\",
        r"\toprule", head, r"\midrule\endfirsthead",
        r"\multicolumn{" + str(k + 8) + r"}{l}{\textit{Continued}}\\",
        r"\toprule", head, r"\midrule\endhead", r"\bottomrule\endfoot",
        *[" & ".join(map(str, r)) + r"\\" for r in rows], r"\end{longtable}\endgroup", ""])


def power_gap(data):
    """Largest absolute GS-minus-BH power difference over calibrated arms, cells and levels (points)."""
    gaps = []
    for df in data.values():
        sub = df[df.calibration.isin(("NS", "TS"))]
        wide = sub.pivot_table(index=["cell", "calibration", "q"], columns="method", values="power_mean")
        gaps.append(float((wide["GS"] - wide["BH"]).abs().max()))
    return 100 * max(gaps)


# ---------------------------------------------------------------------------
# Numbers quoted in the text
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Statements made in the prose
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
