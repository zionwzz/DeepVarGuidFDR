"""Null tail calibration of the patient radius (main-text figure).

For true-null patients with n = 100 independent epochs, the script compares the
empirical tail probability P(S > lambda) with its nominal value
exp(-lambda^2/2), for three versions of the radius:
  analytic      Gaussian pair, fitted scale network correct,
  analytic, 3%  Gaussian pair, fitted scale network 3% too small,
  normal score  pair after calibration on an independent cohort of 200
                patients that shares the 3% scale error.
Three innovation laws are used: Gaussian, t5, and skewed (chi-square 4).

    python -m simulations.figure_null_tails
writes figures/null_tails.{pdf,png} and simulations/results/null_tails.csv.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from simulations import core
from simulations.simulation_base import NormalScoreCalibration, exact_pairs, _innovations

ROOT = Path(__file__).resolve().parents[1]
N_EPOCH, N_PATIENTS, CHUNK, N_CAL = 100, 600_000, 50_000, 200
LAWS = (("gauss", "Gaussian innovations"), ("t5", "$t_5$ innovations"), ("skew", r"Skewed ($\chi^2_4$) innovations"))
NOMINAL = np.logspace(-1, -5, 17)


def radii(rng, law):
    cal = _innovations(rng, law, (N_CAL, N_EPOCH)) / 0.97          # shares the 3% scale error
    ns = NormalScoreCalibration([cal])
    w1 = np.ones((CHUNK, N_EPOCH))
    out = {"analytic": [], "analytic, scale 3% low": [], "normal score, scale 3% low": []}
    for _ in range(N_PATIENTS // CHUNK):
        eta = _innovations(rng, law, (CHUNK, N_EPOCH))
        za, zc, _ = exact_pairs(eta, w1)
        out["analytic"].append(np.hypot(za, zc))
        v = eta / 0.97
        za, zc, _ = exact_pairs(v, w1)
        out["analytic, scale 3% low"].append(np.hypot(za, zc))
        za, zc, _ = exact_pairs(ns.transform(v), w1)
        out["normal score, scale 3% low"].append(np.hypot(za, zc))
    return {k: np.concatenate(v) for k, v in out.items()}


def main():
    rng = core.stable_rng("null_tails", 0, 0, "draws")
    rows = []
    styles = {"analytic": ("#2a78d6", "o", "-"), "analytic, scale 3% low": ("#6250d6", "D", "--"),
              "normal score, scale 3% low": ("#eb6834", "s", "-")}
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True)
    for ax, (law, title) in zip(axes, LAWS):
        S = radii(rng, law)
        lam = np.sqrt(-2 * np.log(NOMINAL))
        for k, s in S.items():
            emp = np.array([np.mean(s > l) for l in lam])
            for nom, e in zip(NOMINAL, emp):
                rows.append({"law": law, "version": k, "nominal": nom, "empirical": e, "n_patients": s.size})
            ok = emp > 0
            col, mk, ls = styles[k]
            ax.plot(NOMINAL[ok], emp[ok], color=col, marker=mk, ms=3.5, lw=1.6, ls=ls, label=k)
        ax.plot([1e-5, 1e-1], [1e-5, 1e-1], color="#8a8984", lw=1, ls=":")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(1.5e-1, 0.7e-5); ax.set_ylim(0.7e-5, 1.5)
        ax.set_title(title, fontsize=9.5, loc="left")
        ax.set_xlabel("Nominal tail probability")
        ax.grid(color="#e6e5e0", lw=.6)
    axes[0].set_ylabel("Empirical null tail probability")
    axes[0].legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.tight_layout()
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures" / "null_tails.pdf", bbox_inches="tight")
    fig.savefig(ROOT / "figures" / "null_tails.png", dpi=200, bbox_inches="tight")
    core.write_csv(ROOT / "simulations" / "results" / "null_tails.csv", rows)


if __name__ == "__main__":
    main()
