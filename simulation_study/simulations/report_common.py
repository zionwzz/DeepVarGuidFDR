"""Helpers of the report scripts: reading the summaries, formatting percentages, figure style and saving."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

from simulations import report_style as rsty

ROOT = Path(__file__).resolve().parents[1]
COLOR = {"analytic": "#8a8984", "NS": "#db5b2c", "TS": "#2f6fb0", "PL": "#7d5ba6"}
REGIME = {"G": "Gaussian, short", "GL": "Gaussian, long", "T": r"$t_5$, short"}


# ---------------------------------------------------------------------------
# Access helpers
# ---------------------------------------------------------------------------


def pick(df, cell, calibration, method="GS", q=.05, baseline=None):
    r = df[(df.cell == cell) & (df.calibration == calibration) & (df.method == method) & np.isclose(df.q, q)]
    if baseline is not None:
        r = r[r.baseline == baseline]
    assert len(r) == 1, (cell, calibration, method, q, baseline, len(r))
    return r.iloc[0]


def pct(r, field="FDP", digits=1):
    x = r[field + "_mean"]
    return "--" if pd.isna(x) else f"{100 * x:.{digits}f}"


def pct_se(r, field="FDP", digits=1):
    x, se = r[field + "_mean"], r[field + "_mcse"]
    return "--" if pd.isna(x) else f"{100 * x:.{digits}f} ({100 * se:.{digits}f})"


def style():
    rsty._style()
    plt.rcParams.update({"font.size": 11, "axes.labelsize": 11, "axes.titlesize": 11,
                         "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10})


def save(fig, name):
    fig.savefig(ROOT / "figures" / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(ROOT / "figures" / f"{name}.png", bbox_inches="tight", dpi=170)
    plt.close(fig)


def reps_phrase(df):
    lo, hi = int(df.n_replicates.min()), int(df.n_replicates.max())
    return str(lo) if lo == hi else f"{lo}--{hi}"


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Supplementary tables
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Numbers quoted in the text
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Qualitative statements of the text, checked against the results
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
