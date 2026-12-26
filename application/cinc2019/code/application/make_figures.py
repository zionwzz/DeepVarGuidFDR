"""Step 4 of the application workflow: figures and tables from the screening output.

Reads the files written by run_application.py (and the extract, for the
figures that show observations) and writes, to --out:

  figures (each as PDF and PNG)
    fig1_calibration_qq        quantile plots of whitened residuals before and after
                               the first calibration stage
    fig2_residual_dependence   residual autocorrelation before and after AR(1) whitening
    fig3_population_fit        held-out agreement of the fitted mean and SD
    fig4_patient_reference     first-stage scores against N(0,1) and the fitted
                               patient-level reference
    fig5_patient_map           level and volatility scores of the screened patients,
                               with the selection boundary (primary analysis)
    fig6_patient_map_two_stage the same for the two-stage sensitivity analysis
    fig7_signatures            reported signatures of the selected patients in effect units
    fig8_trajectories          observations of selected and typical patients
    fig9_analysis_agreement    discoveries of the four analyses in each split
    fig10_discovery_curve      discoveries against the nominal level (descriptive)
    fig11_outcomes             outcomes of selected and other patients (with --outcomes)
  tables
    summary_by_split.csv, selected_patients.csv, agreement.csv, trajectory_patients.csv
  figure_notes.md              what each figure shows, with the numbers to quote

Figures 1 to 4 are diagnostics and are to be read before the discovery sets.
Figure 8 and the tables selected_patients.csv and trajectory_patients.csv show
patient-level data: check the data use agreement before sharing them.

    python application/make_figures.py --results work/results --extract work/extract.csv --out work/figures
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle
from scipy import stats

# Ink and chrome.  The analysis colours are those of the paper's figures: grey for analytic
# calibration, orange for the first stage, blue for two-stage calibration.  Orange, blue and
# green were checked for colour-vision separation and for contrast on a white surface.
INK, INK2, MUTED, GRID, AXIS, FAINT = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#d9d8d2"
COLOR = {"analytic": "#8a8984", "normal_score": "#db5b2c", "two_stage": "#2f6fb0", "tolerance": "#12946a"}
LABEL = {"analytic": "Analytic Gaussian", "normal_score": "First stage (primary)",
         "two_stage": "Two-stage (sensitivity)", "tolerance": "Tolerance null"}
SELECTED = {"normal_score": "selected_normal_score", "two_stage": "selected_two_stage",
            "analytic": "selected_analytic", "tolerance": "selected_tolerance"}
ANALYSES = ("analytic", "normal_score", "two_stage", "tolerance")


def style():
    plt.rcParams.update({
        "font.size": 8.5, "font.family": "sans-serif", "axes.titlesize": 9, "axes.labelsize": 8.5,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "grid.color": GRID, "grid.linewidth": 0.6,
        "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 1.6, "lines.solid_capstyle": "round",
        "figure.dpi": 110, "savefig.dpi": 220, "savefig.bbox": "tight", "pdf.fonttype": 42})


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)
    return name


def panels(n, width=7.0, height=2.6, ncols=3, **kw):
    ncols = min(n, ncols)
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, height * nrows), squeeze=False, **kw)
    flat = list(axes.ravel())
    for ax in flat[n:]:
        ax.set_visible(False)
    return fig, flat[:n]


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

def fig_calibration_qq(quantiles, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.3), sharex=True, sharey=True)
    series = (("whitened_residual", COLOR["analytic"], "Whitened residuals"),
              ("normal_score", COLOR["normal_score"], "Normal scores (first stage)"))
    lim = 4.2
    for ax, (cohort, title) in zip(axes, (("calibration", "Calibration patients"),
                                         ("test", "Screened patients (held out)"))):
        ax.plot([-lim, lim], [-lim, lim], color=INK2, lw=0.7, zorder=1)
        for quantity, colour, _ in series:
            d = quantiles[(quantiles.cohort == cohort) & (quantiles.quantity == quantity)]
            for _, g in d.groupby("split"):
                ax.plot(g.normal_quantile, g.empirical_quantile, color=colour, lw=1.3, alpha=0.85, zorder=2)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Standard normal quantile")
        ax.set_xlim(-3.5, 3.5); ax.set_ylim(-lim, lim)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True)
    axes[0].set_ylabel("Empirical quantile")
    handles = [Line2D([], [], color=c, lw=1.8, label=lab) for _, c, lab in series]
    handles.append(Line2D([], [], color=INK2, lw=0.7, label="N(0,1)"))
    fig.tight_layout()
    fig.legend(handles=handles, loc="upper center", ncols=3, bbox_to_anchor=(0.5, 0.02), columnspacing=2.0)
    return save(fig, out, "fig1_calibration_qq")


def expected_acf(rho, n, lags, series=4000, seed=0):
    """Mean sample autocorrelation of Gaussian AR(1) series of length n (by simulation).

    With short series the sample autocorrelation is biased downwards, so the fitted model is
    compared with the data through this expectation and not through rho**lag.
    """
    rng = np.random.default_rng(seed)
    e = rng.normal(size=(series, n))
    x = np.empty_like(e)
    x[:, 0] = e[:, 0]
    for t in range(1, n):
        x[:, t] = rho * x[:, t - 1] + math.sqrt(1 - rho**2) * e[:, t]
    x = x - x.mean(1, keepdims=True)
    return np.array([np.mean((x[:, lag:] * x[:, :-lag]).sum(1) / (x**2).sum(1)) for lag in lags])


def fig_residual_dependence(diag, n_epochs, out):
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    lags = np.arange(1, len(diag[0]["acf_standardised_residuals"]) + 1)
    ax.axhline(0, color=AXIS, lw=0.8)
    for key, colour, label in (("acf_standardised_residuals", COLOR["analytic"], "Standardised residuals"),
                               ("acf_whitened_residuals", COLOR["normal_score"], "After AR(1) whitening")):
        values = np.array([d[key] for d in diag], float)
        for row in values:
            ax.plot(lags, row, color=colour, lw=0.8, alpha=0.45)
        ax.plot(lags, values.mean(0), color=colour, lw=1.8, marker="o", ms=5.5, mec="white", mew=1.0, label=label)
    rho = float(np.mean([d["rho_hat"] for d in diag]))
    ax.plot(lags, expected_acf(rho, n_epochs, lags), color=INK2, lw=0.9, ls=(0, (4, 2)),
            label=f"Expected under AR(1) with correlation {rho:.2f}\nand {n_epochs} epochs")
    ax.set_xticks(lags)
    ax.set_xlabel("Lag (epochs)"); ax.set_ylabel("Mean sample autocorrelation")
    ax.grid(True, axis="y")
    ax.legend(loc="upper right")
    return save(fig, out, "fig2_residual_dependence")


def fig_population_fit(extract, out, response_label):
    held = extract[extract.role.isin(["calibration", "test"])]
    held = held.drop_duplicates(["patient_id", "epoch"])       # a patient is held out in several splits
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
    sd = np.exp(held.log_sd_hat)
    groups = pd.qcut(held.mu_hat, 10, duplicates="drop")
    x, y = held.groupby(groups, observed=True).mu_hat.mean(), held.groupby(groups, observed=True).y.mean()
    groups = pd.qcut(sd, 10, duplicates="drop")
    xs = sd.groupby(groups, observed=True).mean()
    ys = (held.y - held.mu_hat).groupby(groups, observed=True).std()
    for ax, (a, b, title, xl, yl) in zip(axes, (
            (x, y, "Mean", f"Fitted mean, {response_label}", f"Observed mean, {response_label}"),
            (xs, ys, "Standard deviation", "Fitted SD", "SD of residuals"))):
        lo, hi = min(a.min(), b.min()), max(a.max(), b.max())
        pad = 0.06 * (hi - lo if hi > lo else 1.0)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=INK2, lw=0.7)
        ax.plot(a, b, ls="none", marker="o", ms=6, color=INK2, mec="white", mew=1.0)
        ax.set_xlim(lo - pad, hi + pad); ax.set_ylim(lo - pad, hi + pad)
        ax.set_title(title, loc="left")
        ax.set_xlabel(xl); ax.set_ylabel(yl)
        ax.grid(True)
    return save(fig, out, "fig3_population_fit")


def fig_patient_reference(screen, cal_pairs, diag, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)
    grid = np.linspace(-4.5, 4.5, 400)
    for ax, (col, name, title) in zip(axes, (("Z_level_ns", "a", "Level score"),
                                            ("Z_scale_ns", "c", "Volatility score"))):
        z = np.r_[cal_pairs[col].to_numpy(), screen[col].to_numpy()]
        ax.hist(np.clip(z, -4.5, 4.5), bins=np.linspace(-4.5, 4.5, 37), density=True, color=FAINT, rwidth=0.88)
        ax.plot(grid, stats.norm.pdf(grid), color=INK2, lw=1.1, label="N(0,1): what the first stage assumes")
        for d in diag:
            ax.plot(grid, stats.norm.pdf(grid, d[f"ref_mu_{name}"], d[f"ref_s_{name}"]),
                    color=COLOR["two_stage"], lw=1.0, alpha=0.55)
        mu = float(np.mean([d[f"ref_mu_{name}"] for d in diag])); s = float(np.mean([d[f"ref_s_{name}"] for d in diag]))
        ax.plot([], [], color=COLOR["two_stage"], lw=1.6, label="Fitted patient-level reference, by split")
        ax.set_title(f"{title}: fitted location {mu:+.2f}, scale {s:.2f}", loc="left")
        ax.set_xlabel("First-stage score"); ax.set_xlim(-4.5, 4.5)
    axes[0].set_ylabel("Density")
    fig.tight_layout()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncols=2, bbox_to_anchor=(0.5, 0.02), columnspacing=1.6)
    return save(fig, out, "fig4_patient_reference")


# ---------------------------------------------------------------------------
# Discoveries
# ---------------------------------------------------------------------------

def boundary_radius(radius, selected, m, q):
    """Radius between the selected and the other patients; the first penalty if none is selected."""
    if selected.any() and (~selected).any():
        return 0.5 * (radius[selected].min() + radius[~selected].max())
    if selected.any():
        return 0.98 * radius.min()
    return math.sqrt(2 * math.log(m / q))


def fig_patient_map(screen, q, out, analysis="normal_score", name="fig5_patient_map"):
    cols = ("Z_level_ns", "Z_scale_ns") if analysis == "normal_score" else ("Z_level_ts", "Z_scale_ts")
    sel_col, colour = SELECTED[analysis], COLOR[analysis]
    splits = sorted(screen.split.unique())
    fig, axes = panels(len(splits), height=2.55, sharex=True, sharey=True)
    free = [ax for ax in fig.axes if not ax.get_visible()]
    lim = float(np.ceil(min(9.0, max(4.6, np.abs(screen[list(cols)].to_numpy()).max() + 0.4))))
    for ax, split in zip(axes, splits):
        d = screen[screen.split == split]
        z = d[list(cols)].to_numpy(); sel = d[sel_col].to_numpy(bool)
        radius = np.linalg.norm(z, axis=1)
        z = np.clip(z, -lim, lim)
        for sign in (1, -1):
            ax.plot([-lim, lim], [-sign * lim, sign * lim], color=GRID, lw=0.6, zorder=1)
        ax.add_patch(Circle((0, 0), boundary_radius(radius, sel, len(d), q), fill=False, ec=INK2, lw=0.9, zorder=2))
        ax.scatter(z[~sel, 0], z[~sel, 1], s=11, color=AXIS, edgecolors="white", linewidths=0.4, zorder=3)
        ax.scatter(z[sel, 0], z[sel, 1], s=30, color=colour, edgecolors="white", linewidths=0.8, zorder=4)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal", adjustable="box")
        ticks = [-5, 0, 5] if lim >= 5 else [-4, 0, 4]
        ax.set_xticks(ticks); ax.set_yticks(ticks)
        ax.set_title(f"Split {split}: {int(sel.sum())} of {len(d)} selected", loc="left")
    columns = axes[0].get_subplotspec().get_gridspec().ncols
    for k, ax in enumerate(axes):
        ax.set_xlabel("Level score"); ax.set_ylabel("Volatility score")
        if k % columns:
            ax.set_ylabel("")
        if k + columns < len(axes):
            ax.set_xlabel("")
        else:
            ax.tick_params(labelbottom=True)
    handles = [Line2D([], [], ls="none", marker="o", ms=6, color=colour, mec="white", label="Selected patient"),
               Line2D([], [], ls="none", marker="o", ms=4, color=AXIS, mec="white", label="Other screened patient"),
               Line2D([], [], color=INK2, lw=0.9, label="Selection boundary"),
               Line2D([], [], color=GRID, lw=0.9, label="Equal level and volatility evidence")]
    fig.subplots_adjust(hspace=0.32, wspace=0.12)
    if free:
        free[0].set_visible(True); free[0].axis("off")
        free[0].legend(handles=handles, loc="center left", handletextpad=0.8, labelspacing=0.9)
    else:
        fig.legend(handles=handles, loc="upper center", ncols=2, bbox_to_anchor=(0.5, 0.0), columnspacing=2.0)
    return save(fig, out, name)


def fig_signatures(screen, tolerance, out, response_label):
    sel = screen[screen.selected_normal_score]
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    da, dc = tolerance["delta_a"], tolerance["delta_c"]
    ax.add_patch(Rectangle((-da, math.exp(-dc)), 2 * da, math.exp(dc) - math.exp(-dc), fc="#f0efec", ec=AXIS, lw=0.6, zorder=1))
    ax.axvline(0, color=AXIS, lw=0.8, zorder=1); ax.axhline(1, color=AXIS, lw=0.8, zorder=1)
    raw_x, raw_y = sel.level_estimate, np.exp(sel.log_sd_estimate)
    x, y = sel.signature_level, np.exp(sel.signature_log_sd)
    for a, b, c, d in zip(raw_x, raw_y, x, y):
        ax.plot([a, c], [b, d], color=AXIS, lw=0.7, zorder=2)
    ax.plot(raw_x, raw_y, ls="none", marker="o", ms=4, mfc="white", mec=MUTED, mew=0.8, zorder=3, label="Unshrunken estimate")
    ax.plot(x, y, ls="none", marker="o", ms=6, color=COLOR["normal_score"], mec="white", mew=0.9, zorder=4,
            label="Reported signature")
    ax.set_yscale("log")
    ratios = [r for r in (0.25, 0.5, 0.67, 1, 1.5, 2, 3, 4, 6) if raw_y.size == 0 or 0.8 * min(raw_y.min(), y.min()) <= r <= 1.25 * max(raw_y.max(), y.max())]
    ax.set_yticks(ratios or [1]); ax.set_yticks([], minor=True)
    ax.set_yticklabels([f"{r:g}" for r in (ratios or [1])])
    ax.set_xlabel(f"Level departure, {response_label}"); ax.set_ylabel("Ratio of residual standard deviations")
    ax.grid(True)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Rectangle((0, 0), 1, 1, fc="#f0efec", ec=AXIS, lw=0.6)); labels.append("Tolerance region")
    ax.legend(handles, labels, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    return save(fig, out, "fig7_signatures")


def choose_trajectories(screen):
    """Up to eight (split, patient) pairs: the four extreme signatures, two further selected, two typical."""
    sel = screen[screen.selected_normal_score]
    radius = np.hypot(screen.Z_level_ns, screen.Z_scale_ns)
    chosen, rows = set(), []

    def add(row, label):
        key = (row.split, row.patient_id)
        if key not in chosen:
            chosen.add(key); rows.append((row, label))

    if len(sel):
        for column, largest, label in (("signature_level", True, "Higher level"), ("signature_level", False, "Lower level"),
                                       ("signature_log_sd", True, "Higher volatility"), ("signature_log_sd", False, "Lower volatility")):
            row = sel.loc[sel[column].idxmax() if largest else sel[column].idxmin()]
            if (row[column] > 0) == largest and row[column] != 0:
                add(row, label)
        for index in radius[sel.index].sort_values(ascending=False).index:
            if len(rows) >= 6:
                break
            add(screen.loc[index], "Selected")
    rest = screen[~screen.selected_normal_score]
    if len(rest):
        order = radius[rest.index].sort_values()
        for index in order.index[[len(order) // 2, len(order) // 4]]:
            add(screen.loc[index], "Not selected")
    return rows[:8]


def fig_trajectories(screen, extract, out, response_label):
    rows = choose_trajectories(screen)
    fig, axes = panels(len(rows), ncols=4, height=2.25, sharex=True, sharey=True)
    record = []
    for ax, (letter, (row, label)) in zip(axes, zip("ABCDEFGH", rows)):
        d = extract[(extract.split == row.split) & (extract.patient_id == row.patient_id)].sort_values("epoch")
        sd = np.exp(d.log_sd_hat)
        ax.fill_between(d.epoch, d.mu_hat - 2 * sd, d.mu_hat + 2 * sd, color=FAINT, lw=0, zorder=1)
        ax.plot(d.epoch, d.mu_hat, color=MUTED, lw=1.2, zorder=2)
        colour = COLOR["normal_score"] if row.selected_normal_score else INK2
        ax.plot(d.epoch, d.y, color=colour, lw=1.2, marker="o", ms=3.4, mec="white", mew=0.5, zorder=3)
        detail = (f"est. {row.level_estimate:+.2f}, SD \u00d7{math.exp(row.log_sd_estimate):.2f}"
                  if row.selected_normal_score else "signature zero")
        ax.set_title(f"{letter}. {label}\n{detail}", loc="left", fontsize=7.3)
        ax.grid(True, axis="y")
        record.append({"panel": letter, "split": int(row.split), "patient_id": row.patient_id, "description": label})
    for k, ax in enumerate(axes):
        ax.set_xlabel("Epoch" if k + 4 >= len(axes) else "")
        ax.set_ylabel(response_label if k % 4 == 0 else "")
        if k + 4 >= len(axes):
            ax.tick_params(labelbottom=True)
    handles = [Line2D([], [], color=COLOR["normal_score"], lw=1.2, marker="o", ms=3.4, label="Observed, selected patient"),
               Line2D([], [], color=INK2, lw=1.2, marker="o", ms=3.4, label="Observed, patient not selected"),
               Line2D([], [], color=MUTED, lw=1.2, label="Fitted population mean"),
               Rectangle((0, 0), 1, 1, fc=FAINT, label="Fitted mean plus or minus 2 fitted SD")]
    fig.subplots_adjust(hspace=0.42, wspace=0.1)
    fig.legend(handles=handles, loc="upper center", ncols=2, bbox_to_anchor=(0.5, 0.0), columnspacing=2.0)
    return save(fig, out, "fig8_trajectories"), pd.DataFrame(record)


def fig_analysis_agreement(diag, out):
    splits = [d["split"] for d in diag]
    key = {"analytic": "discoveries_analytic", "normal_score": "discoveries_normal_score",
           "two_stage": "discoveries_two_stage", "tolerance": "discoveries_tolerance"}
    fig, ax = plt.subplots(figsize=(max(4.2, 0.85 * len(splits) + 2.3), 2.9))
    width = 0.17
    for j, analysis in enumerate(ANALYSES):
        values = [d[key[analysis]] for d in diag]
        ax.bar(np.arange(len(splits)) + (j - 1.5) * width, values, width=width * 0.8, color=COLOR[analysis],
               label=LABEL[analysis], zorder=3)
    ax.set_xticks(np.arange(len(splits))); ax.set_xticklabels([f"Split {s}" for s in splits])
    ax.set_ylabel(f"Patients selected (of {diag[0]['m_test']})")
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.grid(True, axis="y"); ax.tick_params(axis="x", length=0)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    return save(fig, out, "fig9_analysis_agreement")


def fig_discovery_curve(curve, q, out):
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    levels = sorted(curve.q.unique())
    position = {level: k for k, level in enumerate(levels)}
    if q in position:
        ax.axvline(position[q], color=AXIS, lw=0.8)
        ax.annotate("level of the analysis", (position[q], 1.0), xycoords=("data", "axes fraction"), xytext=(4, -9),
                    textcoords="offset points", color=INK2, fontsize=7.5)
    for j, analysis in enumerate(ANALYSES):
        d = curve[curve.analysis == analysis]
        mean = d.groupby("q").discoveries.mean().reindex(levels)
        lo, hi = d.groupby("q").discoveries.min().reindex(levels), d.groupby("q").discoveries.max().reindex(levels)
        x = [position[level] + 0.07 * (j - 1.5) for level in levels]
        ax.vlines(x, lo, hi, color=COLOR[analysis], lw=0.9, alpha=0.6)
        ax.plot(x, mean, color=COLOR[analysis], marker="o", ms=5.5, mec="white", mew=1.0, label=LABEL[analysis])
    ax.set_xticks(range(len(levels))); ax.set_xticklabels([f"{level:.2f}" for level in levels])
    ax.set_xlabel("Nominal FDR level"); ax.set_ylabel("Patients selected per split")
    ax.set_ylim(bottom=0); ax.grid(True, axis="y")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    return save(fig, out, "fig10_discovery_curve")


def fig_outcomes(screen, outcomes, out):
    columns = [c for c in outcomes.columns if c != "patient_id" and pd.api.types.is_numeric_dtype(outcomes[c])][:4]
    d = screen.merge(outcomes, on="patient_id", how="left")
    fig, axes = panels(len(columns), ncols=2, height=2.4, width=7.0)
    rng = np.random.default_rng(0)
    summary = []
    for ax, column in zip(axes, columns):
        for k, (selected, label, colour) in enumerate(((False, "Not selected", INK2), (True, "Selected", COLOR["normal_score"]))):
            values = d.loc[d.selected_normal_score == selected, column].dropna().to_numpy(float)
            if values.size == 0:
                continue
            ax.scatter(values, k + rng.uniform(-0.16, 0.16, values.size), s=7, color=colour, alpha=0.35, linewidths=0, zorder=2)
            q1, med, q3 = np.quantile(values, [0.25, 0.5, 0.75])
            ax.plot([q1, q3], [k + 0.3, k + 0.3], color=colour, lw=2.2, solid_capstyle="butt", zorder=3)
            ax.plot([med], [k + 0.3], marker="o", ms=6, color=colour, mec="white", mew=1.0, zorder=4)
            summary.append({"outcome": column, "group": label, "patients": int(values.size), "median": float(med),
                            "lower_quartile": float(q1), "upper_quartile": float(q3), "mean": float(values.mean())})
        ax.set_yticks([0, 1]); ax.set_yticklabels(["Not selected", "Selected"]); ax.set_ylim(-0.5, 1.7)
        ax.set_xlabel(column.replace("_", " ")); ax.grid(True, axis="x"); ax.tick_params(axis="y", length=0)
        ax.set_title("Points: patients. Bar: quartiles, with the median", loc="left", fontsize=7.5, color=INK2)
    return save(fig, out, "fig11_outcomes"), pd.DataFrame(summary)


# ---------------------------------------------------------------------------
# Tables and notes
# ---------------------------------------------------------------------------

def tables(screen, diag, out):
    keep = ["split", "m_test", "n_calibration", "rho_hat", "location_hat", "scale_hat", "calibration_normal_score_sd",
            "test_normal_score_sd", "ref_mu_a", "ref_s_a", "ref_df_a", "ref_mu_c", "ref_s_c", "ref_df_c",
            "discoveries_normal_score", "discoveries_two_stage", "discordant_normal_score_vs_two_stage",
            "discoveries_analytic", "discoveries_tolerance"]
    summary = pd.DataFrame([{k: d[k] for k in keep if k in d} for d in diag])
    summary.to_csv(out / "summary_by_split.csv", index=False)
    sel = screen[screen.selected_normal_score | screen.selected_two_stage].copy()
    sel["sd_ratio"] = np.exp(sel.signature_log_sd)
    sel["sd_ratio_two_stage"] = np.exp(sel.signature_log_sd_two_stage)
    sel[["split", "patient_id", "n_epochs", "selected_normal_score", "selected_two_stage", "selected_tolerance",
         "larger_coordinate", "Z_level_ns", "Z_scale_ns", "signature_level", "sd_ratio",
         "signature_level_two_stage", "sd_ratio_two_stage"]].to_csv(out / "selected_patients.csv", index=False)
    rows = []
    for split, d in screen.groupby("split"):
        a, b = d.selected_normal_score.to_numpy(bool), d.selected_two_stage.to_numpy(bool)
        rows.append({"split": int(split), "both": int((a & b).sum()), "first_stage_only": int((a & ~b).sum()),
                     "two_stage_only": int((~a & b).sum()), "neither": int((~a & ~b).sum()),
                     "analytic": int(d.selected_analytic.sum()), "tolerance": int(d.selected_tolerance.sum()),
                     "first_stage_level_larger": int((a & (d.larger_coordinate == "level")).sum()),
                     "first_stage_volatility_larger": int((a & (d.larger_coordinate == "scale")).sum())})
    agreement = pd.DataFrame(rows)
    agreement.to_csv(out / "agreement.csv", index=False)
    return summary, agreement


def notes(summary, agreement, info, names, out):
    r = lambda column: f"{summary[column].min():.2f} to {summary[column].max():.2f}"
    total = lambda column: int(agreement[column].sum())
    m = int(summary.m_test.sum())
    lines = [
        "# Figure notes", "",
        f"Nominal level {info['q']:g}; level tolerance {info['tolerance']['delta_a']:g} response units; "
        f"tolerated SD ratio {math.exp(info['tolerance']['delta_c']):.2f}; {len(summary)} splits; "
        f"{m} screened patient-split pairs in all." + (" **Synthetic check, not patient data.**" if info.get("synthetic_check") else ""), "",
        "Read the diagnostics (Figures 1 to 4) before the discovery sets. FDR is targeted within each split; "
        "numbers pooled over splits are descriptive.", "",
        "## Diagnostics", "",
        f"- **Figure 1** ({names['qq']}). Quantiles of the whitened residuals against the standard normal law, before "
        "(grey) and after (orange) the first calibration stage, one line per split. Left: calibration patients, whose "
        "normal scores follow the diagonal by construction. Right: screened patients, who were not used for "
        f"calibration. SD of normal scores: calibration {r('calibration_normal_score_sd')}, screened {r('test_normal_score_sd')}. "
        "Grey lines that leave the diagonal in the tails mean that the analytic and tolerance-null analyses are not calibrated.",
        f"- **Figure 2** ({names['acf']}). Mean autocorrelation of residuals in calibration patients. Estimated working "
        f"correlation: {r('rho_hat')}. After whitening the values should be near zero (slightly negative, of order "
        "minus one over the number of epochs). A pattern that an AR(1) model cannot produce argues for the two-stage analysis.",
        f"- **Figure 3** ({names['fit']}). Held-out patients, in tenths of the fitted values: observed against fitted mean, "
        "and residual SD against fitted SD. Points on the diagonal mean that the networks transfer to new patients on average. "
        "A constant offset or factor is absorbed by the first stage; a curved pattern is not.",
        f"- **Figure 4** ({names['reference']}). First-stage scores of calibration and screened patients, with the "
        f"N(0,1) density and the fitted patient-level reference of each split. Fitted location: level {r('ref_mu_a')}, "
        f"volatility {r('ref_mu_c')}. Fitted scale: level {r('ref_s_a')}, volatility {r('ref_s_c')}. "
        "A scale near one means that the second stage has little to correct. A scale well above one is consistent with "
        "patient-level baseline or dependence error, or with many nonnull patients; the figure does not say which.", "",
        "## Discoveries", "",
        f"- **Figure 5** ({names['map']}). Primary analysis. First-stage level and volatility scores of the screened "
        f"patients; {total('both') + total('first_stage_only')} of {m} selected over all splits "
        f"({total('first_stage_level_larger')} with the larger score in level, {total('first_stage_volatility_larger')} in volatility). "
        "The attribution to a coordinate is descriptive; no error rate is claimed for it.",
        f"- **Figure 6** ({names['map_ts']}). The same for the two-stage sensitivity analysis: "
        f"{total('both') + total('two_stage_only')} selected; {total('both')} by both analyses, "
        f"{total('first_stage_only')} by the first stage only, {total('two_stage_only')} by the two-stage analysis only.",
        f"- **Figure 7** ({names['signatures']}). Reported signatures of the patients selected by the primary analysis, in "
        "effect units, joined to their unshrunken estimates. The shaded rectangle is the tolerance region. "
        "The estimates are not corrected for selection and carry no intervals.",
        f"- **Figure 8** ({names['trajectories']}). Observations of selected and typical patients with the fitted "
        "population mean and a band of two fitted SDs. Panel titles give the unshrunken level estimate and SD ratio. "
        "Patient-level data: check the data use agreement before sharing. "
        "The table trajectory_patients.csv says which patient is in which panel and must stay with the data.",
        f"- **Figure 9** ({names['agreement']}). Patients selected by each analysis in each split. Totals: analytic "
        f"{total('analytic')}, first stage {total('both') + total('first_stage_only')}, two-stage "
        f"{total('both') + total('two_stage_only')}, tolerance null {total('tolerance')}. The gap between the analytic and "
        "the calibrated analyses is informative about calibration, not about patients.",
        f"- **Figure 10** ({names['curve']}). Patients selected per split against the nominal level: mean over splits, with "
        "the range. Descriptive; the level was fixed in advance.",
    ]
    if "outcomes" in names:
        lines.append(f"- **Figure 11** ({names['outcomes']}). Outcomes of selected and other screened patients. Descriptive: "
                     "the outcomes took no part in the screen and do not validate its error rate.")
    (out / "figure_notes.md").write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--results", required=True, help="folder written by run_application.py")
    ap.add_argument("--extract", help="extract used for the screen; needed for Figures 3 and 8")
    ap.add_argument("--out", required=True)
    ap.add_argument("--outcomes", help="CSV with patient_id and numeric outcome columns (optional)")
    ap.add_argument("--response-label", default="response units")
    a = ap.parse_args()
    results, out = Path(a.results), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    style()
    info = json.loads((results / "split_diagnostics.json").read_text())
    diag = info["splits"]
    screen = pd.read_csv(results / "patient_screening.csv")
    cal_pairs = pd.read_csv(results / "calibration_pairs.csv")
    names = {"qq": fig_calibration_qq(pd.read_csv(results / "calibration_quantiles.csv"), out),
             "acf": fig_residual_dependence(diag, int(cal_pairs.n_epochs.median()), out),
             "reference": fig_patient_reference(screen, cal_pairs, diag, out),
             "map": fig_patient_map(screen, info["q"], out),
             "map_ts": fig_patient_map(screen, info["q"], out, "two_stage", "fig6_patient_map_two_stage"),
             "signatures": fig_signatures(screen, info["tolerance"], out, a.response_label),
             "agreement": fig_analysis_agreement(diag, out),
             "curve": fig_discovery_curve(pd.read_csv(results / "discovery_curve.csv"), info["q"], out),
             "fit": "needs --extract", "trajectories": "needs --extract"}
    if a.extract:
        extract = pd.read_parquet(a.extract) if a.extract.endswith(".parquet") else pd.read_csv(a.extract)
        names["fit"] = fig_population_fit(extract, out, a.response_label)
        names["trajectories"], chosen = fig_trajectories(screen, extract, out, a.response_label)
        chosen.to_csv(out / "trajectory_patients.csv", index=False)
    if a.outcomes:
        names["outcomes"], outcome_summary = fig_outcomes(screen, pd.read_csv(a.outcomes), out)
        outcome_summary.to_csv(out / "outcome_summary.csv", index=False)
    summary, agreement = tables(screen, diag, out)
    notes(summary, agreement, info, names, out)
    print("wrote", len([n for n in names.values() if n.startswith("fig")]), "figures and the tables to", out)


if __name__ == "__main__":
    main()
