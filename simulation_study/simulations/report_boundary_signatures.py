"""Displays of the paper from the three experiments that do not involve the two-stage calibration.

    boundary experiment      records simulations/results/boundary_experiment (runner simulations/boundary_experiment.py):
                             the figure of the boundary experiment, the table of the three directions of departure and
                             every cell at both nominal levels
    reported signatures      records simulations/results/signature_experiment (runner simulations/signature_experiment.py):
                             the table that compares the signatures of group SLOPE with the raw effects of the patients
                             selected by the BH procedure
    null tails of the radius simulations/figure_null_tails.py, which draws its own figure and writes
                             simulations/results/null_tails.csv

    python3 -m simulations.report_boundary_signatures --out report_boundary_signatures

writes in <out>:
    figures/task_boundary.pdf, .png      figure of the boundary experiment
    tab_task_directions.tex              power by direction of departure at m = 2000, beta = 0.5
    tab_signature_comparison.tex         estimation error and repeatability of the reported signatures
    boundary_all_cells.csv               every cell of the boundary experiment, both nominal levels, three procedures
    complete_tables.tex                  source of the file complete_tables.pdf of the repository: the design of the two
                                         experiments, every cell of the boundary experiment at both nominal levels, and
                                         the table of the reported signatures at both nominal levels
    numbers.json                         the numbers that the paper quotes from these experiments

complete_tables.pdf is made from its source with pdflatex, run twice in <out>.  The figure function and the two tables of
the paper are those of report_boundary.py and report_signatures.py, called on these two sets of records only.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd

from simulations import report_signatures as rsig
from simulations import report_boundary as rbnd

ROOT = Path(__file__).resolve().parents[1]
RATIOS = (0.5, 0.8, 1.0, 1.2, 1.5, 2.0, 3.0)


def all_cells(D):
    """One row per cell, nominal level and procedure: power, FDP and FDP plus FNR in per cent, with standard errors."""
    d = D[D.calibration == "analytic"].copy()
    cell = d.cell.str.extract(r"B_m(?P<m>\d+)_b(?P<beta>[0-9.]+)_x(?P<ratio>[0-9.]+)(?:_(?P<direction>level|scale))?")
    d["m"], d["beta"], d["r_over_beta"] = cell.m.astype(int), cell.beta.astype(float), cell.ratio.astype(float)
    d["direction"] = cell.direction.fillna("joint")
    keep = {"FDP_mean": "FDR", "FDP_mcse": "FDR_se", "power_mean": "power", "power_mcse": "power_se",
            "risk_mean": "FDP_plus_FNR", "risk_mcse": "FDP_plus_FNR_se"}
    out = d[["m", "beta", "r_over_beta", "direction", "q", "method"] + list(keep)].rename(columns=keep)
    out[list(keep.values())] = (100 * out[list(keep.values())]).round(2)
    return out.sort_values(["direction", "m", "beta", "r_over_beta", "q", "method"]).reset_index(drop=True)


def numbers(D, A):
    power = lambda cell, method: round(100 * float(rbnd.row(D, cell, "analytic", method, 0.1).power_mean), 1)
    cell = lambda m, ratio, direction="": f"B_m{m}_b0.5_x{ratio}" + (f"_{direction}" if direction else "")
    n = {"boundary": {
            "cells": int(D.cell.nunique()),
            "m2000_beta0.5_ratio2": {k: {m: power(cell(2000, 2.0, d), m) for m in ("GS", "BH", "Union")}
                                    for k, d in (("joint", ""), ("level", "level"), ("scale", "scale"))},
            "GS_power_beta0.5_by_m": {str(r): [power(cell(m, r), "GS") for m in (500, 2000, 20000)] for r in (0.5, 1.0, 2.0)},
            "largest_gap_GS_BH_power_joint_grid": round(100 * max(
                abs(float(rbnd.row(D, f"B_m{m}_b{b}_x{x}", "analytic", "GS", 0.1).power_mean)
                    - float(rbnd.row(D, f"B_m{m}_b{b}_x{x}", "analytic", "BH", 0.1).power_mean))
                for m in (500, 2000, 20000) for b in (0.3, 0.5, 0.7) for x in RATIOS), 2)},
         "signatures": {law: {m: {"all_loss": round(float(rsig.row(A, "A_silu64_" + law, m, baseline="learned").joint_mse_mean), 3)}
                              for m in ("NS-GS", "NS-BH")} for law in ("gauss", "t5")}}
    return n


def signature_table(A):
    """The table of the paper on the reported signatures."""
    tables = rsig.main_tables(A)
    start = tables.index(r"\begin{table}", tables.index("tab:application-simulation"))
    return tables[start:]


BOUNDARY_M, BOUNDARY_BETA = (500, 2000, 20000), (0.3, 0.5, 0.7)
DIRECTIONS = (("", "joint"), ("level", "level only"), ("scale", "scale only"))


def boundary_cells():
    """Cells of the boundary experiment in the order of the tables: (cell name, m, beta, ratio, direction)."""
    cells = [(f"B_m{m}_b{b}_x{x}", m, b, x, "joint") for m in BOUNDARY_M for b in BOUNDARY_BETA for x in RATIOS]
    cells += [(f"B_m2000_b0.5_x{x}_{key}", 2000, 0.5, x, name) for key, name in DIRECTIONS[1:] for x in RATIOS]
    return cells


def boundary_longtable(D, q):
    head = r"$m$ & $\beta$ & $r/\beta$ & Departures & Procedure & FDR & Power & Risk\\"
    rows = []
    for cell, m, b, x, direction in boundary_cells():
        for k, method in enumerate(("GS", "BH", "Union")):
            r = rbnd.row(D, cell, "analytic", method, q)
            setting = f"{m} & {b:g} & {x:g} & {direction}" if k == 0 else " & & & "
            rows.append(f"{setting} & {method} & {rsig.value(r, 'FDP', True, 1)} & {rsig.value(r, 'power', True, 1)} & "
                        f"{rsig.value(r, 'risk', False, 3)}" + (r"\\[2pt]" if k == 2 else r"\\*"))
    caption = (f"Boundary experiment, $q={q:.2f}$: every cell, 500 repetitions. FDR and power are percentages and risk is the mean of "
               r"the false discovery proportion plus one minus power; Monte Carlo standard errors are in parentheses. GS is group "
               r"SLOPE and BH the BH procedure on the same pairs; Union selects a patient when either scalar SLOPE fit, at $q/2$ "
               r"each, selects it. A positive value below the precision shown is marked with $<$.")
    return "\n".join([
        r"\begingroup\footnotesize\setlength{\tabcolsep}{6pt}",
        r"\begin{longtable}{@{}rrrllrrr@{}}",
        r"\caption{" + caption + r"}\label{tab:boundary-" + str(int(round(100 * q))) + r"}\\",
        r"\toprule", head, r"\midrule\endfirsthead",
        r"\multicolumn{8}{l}{\textit{Continued}}\\", r"\toprule", head, r"\midrule\endhead", r"\bottomrule\endfoot",
        *rows, r"\end{longtable}\endgroup", ""])


def signature_rows(A, q):
    rows = []
    for law in ("gauss", "t5"):
        for method in ("NS-GS", "NS-BH"):
            r = rsig.row(A, "A_silu64_" + law, method, q=q, baseline="learned")
            rows.append(" & ".join([("Gaussian" if law == "gauss" else "$t_5$"), method, rsig.value(r, "joint_mse"),
                                    rsig.value(r, "joint_mse_nonnull"), rsig.value(r, "joint_mse_null"),
                                    rsig.value(r, "signature_variation"), rsig.value(r, "jaccard", True, 1),
                                    str(int(r["jaccard_n"]))]) + r"\\")
    return rows


def signature_full_table(A, q):
    return "\n".join([
        r"\begin{table}[htbp]\centering\footnotesize\setlength{\tabcolsep}{5pt}",
        r"\caption{Reported signatures, $q=" + f"{q:.2f}" + r"$: means over 300 repetitions (Monte Carlo standard errors). Loss is the "
        r"mean of $\mathcal I_i(\widehat a_i-a_i)^2+2\nu_i(\widehat c_i-c_i)^2$ over all, nonnull and null screened patients. Change "
        r"is the same weighted squared difference between the signatures of the two draws. Jaccard is the overlap (\%) of the two "
        r"selections, over the repetitions in which at least one of them is not empty, whose number is in the last column.}",
        r"\label{tab:signatures-" + str(int(round(100 * q))) + "}",
        r"\begin{tabular}{@{}llrrrrrr@{}}", r"\toprule",
        r"Law & Procedure & All loss & Nonnull loss & Null loss & Change & Jaccard & Repetitions\\", r"\midrule",
        *signature_rows(A, q), r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])


def complete_tables(D, A):
    """LaTeX source of complete_tables.pdf: designs, every cell of the boundary experiment, the signature tables."""
    sizes = " & ".join(f"{m}" for m in BOUNDARY_M)
    nu = " & ".join(str(math.ceil(10 * math.log(m) ** 2)) for m in BOUNDARY_M)
    support = [f"$\\beta={b:g}$ & " + " & ".join(str(math.floor(m ** (1 - b))) for m in BOUNDARY_M) + r"\\" for b in BOUNDARY_BETA]
    cells = D[D.calibration == "analytic"].cell.nunique()
    assert cells == len(boundary_cells()) == 77 and set(D.reps) == {500}
    assert set(A[A.cell.str.startswith("A_silu64")].reps) == {300}
    a = A.iloc[0]
    assert (int(a.m_tr), int(a.N), int(a.m), int(a.n), float(a.rho), float(a.pi0), float(a.r)) == (783, 168, 168, 24, 0.3, 0.9, 1.0)
    validation = math.ceil(0.1 * int(a.m_tr))
    text = r"""\documentclass[11pt]{article}
\usepackage[margin=1in]{geometry}
\usepackage{amsmath,amssymb,booktabs,longtable}
\setlength{\LTcapwidth}{\textwidth}
\setlength{\abovecaptionskip}{4pt}\setlength{\belowcaptionskip}{6pt}
\title{Complete tables of the boundary experiment and design of the experiment on reported signatures}
\author{}
\date{}
\begin{document}
\maketitle
\vspace{-3em}
\noindent This is the file \texttt{complete\_tables.pdf} of the repository of the paper ``Beyond the Mean: FDR-Controlled Discovery
of Subjects with Atypical Level or Volatility after Flexible Baseline Learning''. Section~\ref{sec:boundary} gives every cell of
the boundary experiment (Section~4.5 of the paper and Supplementary Section~S5.6) at both nominal levels.
Section~\ref{sec:signatures} gives the design of the experiment on the reported signatures (Supplementary Section~S6) and its
table at both nominal levels. The notation is that of the paper. The script
\texttt{simulation\_study/simulations/report\_boundary\_signatures.py} writes the source of this file from the records in
\texttt{simulation\_study/simulations/results/}.

\section{Boundary experiment}
\label{sec:boundary}

\paragraph{Design.} A cell has $m$ patients, of whom exactly $s=\lfloor m^{1-\beta}\rfloor$ are nonnull, chosen at random, and
$\nu=\lceil10(\log m)^2\rceil$ residual degrees of freedom for every patient:
\begin{center}\begin{tabular}{@{}lrrr@{}}
\toprule
 & $m=""" + sizes.replace(" & ", r"$ & $m=") + r"""$\\
\midrule
$\nu$ & """ + nu + r"""\\
$s$, """ + "\n$s$, ".join(support) + r"""
\bottomrule
\end{tabular}\end{center}
The exact sufficient statistics of the Gaussian model with known population functions and correlation are drawn directly,
\[
 Z_{ia}^{\,0}=\epsilon_{ia}(2r_a\log m)^{1/2}+e^{c_i}X_i,\qquad Q_i=e^{2c_i}Y_i,\qquad X_i\sim N(0,1),\quad Y_i\sim\chi^2_\nu,
\]
with $c_i=\epsilon_{ic}(r_c\log m/\nu)^{1/2}$, independent signs $\epsilon_{ia},\epsilon_{ic}=\pm1$ of probability one half and
$r_a+r_c=r$; the shifts are zero for null patients. The scale score is the exact chi-square probability transform of $Q_i$.
The grid crosses $m\in\{500,2000,20000\}$, $\beta\in\{0.3,0.5,0.7\}$ and $r/\beta\in\{0.5,0.8,1,1.2,1.5,2,3\}$ with joint
departures, $r_a=r_c=r/2$, which gives 63 cells. Level-only departures, $r_a=r$, and scale-only departures, $r_c=r$, are added
at $m=2000$, $\beta=0.5$ for the seven ratios, with the supports, signs and latent variables $X_i$, $Y_i$ of the joint cell,
which gives 77 cells. Each cell has 500 repetitions.

\paragraph{Procedures.} GS is group SLOPE on the pair of the level score $Z_{ia}^{\,0}$ and the scale score, with the BH
penalties for the $\chi_2$ radius at the level $q$. BH is the BH procedure at the level $q$ applied to the same radii. Union
applies scalar SLOPE with the two-sided Gaussian BH penalties at $q/2$ to the exact Student level score, based on
$Z_{ia}^{\,0}/(Q_i/\nu)^{1/2}$, and to the scale score, and selects a patient when either fit is not zero.

\paragraph{Summaries.} FDR is the mean false discovery proportion, with zero for an empty selection, and power the mean
proportion of nonnull patients selected. Risk is the false discovery proportion plus one minus power within a repetition,
averaged over repetitions. A Monte Carlo standard error is the standard deviation across repetitions divided by the square root
of their number. The three procedures and the two nominal levels use the same draws.

""" + boundary_longtable(D, 0.05) + "\n" + boundary_longtable(D, 0.10) + r"""
\clearpage
\section{Reported signatures}
\label{sec:signatures}

\paragraph{Cohorts and data.} A repetition has """ + f"{int(a.m_tr)} training patients, {int(a.N)} calibration patients and $m={int(a.m)}$" + r"""
screened patients, each with a series of """ + f"{int(a.n)}" + r""" epochs. Observations are
$y_{it}=g_\mu(x_{it})+a_i+\exp\{g_\sigma(x_{it})+c_i\}e_{it}$. The innovations are independent draws from $N(0,1)$ or from the
$t_5$ law scaled to unit variance, and the serial process is $e_{i1}=\eta_{i1}$, $e_{it}=\rho e_{i,t-1}+(1-\rho^2)^{1/2}\eta_{it}$
with $\rho=0.3$. The covariates and population functions are those of experiment N of the main study (Supplementary
Section~S5.2): a diurnal phase $x_{1t}=\sin(2\pi t/24+\phi_i)$ with uniform random phase, a static patient covariate
$x_2\sim U(-1,1)$ and a stationary AR(1) covariate $x_{3t}$ with coefficient $0.8$, and
\[
 g_\mu(x)=0.6x_1+0.5\tanh(2x_2)+0.3(x_3^2-1),\qquad g_\sigma(x)=0.25x_1x_2+0.15x_3 .
\]

\paragraph{Offsets.} In each of the three cohorts a patient is nonnull with probability $0.1$, independently of the others. A
nonnull patient has a level offset only, a log-scale offset only or both, each with probability one third, so that
$(r_a,r_c)$ is $(r,0)$, $(0,r)$ or $(r/2,r/2)$, with signal strength $r=1$:
\[
 a_i=\epsilon_{ia}(2r_a\log m/\mathcal I_i)^{1/2},\qquad c_i=\epsilon_{ic}(r_c\log m/\nu_i)^{1/2},\qquad \nu_i=n_i-1=23,
\]
with independent signs $\epsilon_{ia},\epsilon_{ic}=\pm1$ of probability one half, where $\mathcal I_i$ is the level
information of the patient under the true scale function and correlation, at the anchor zero. Null patients have
$a_i=c_i=0$.

\paragraph{Networks.} The networks are those of experiment N. Of the training patients, """ + f"{validation}" + r""" chosen at random are
reserved for validation and """ + f"{int(a.m_tr) - validation}" + r""" are used for fitting. Each of the two networks has two 64-unit SiLU
hidden layers. Predictors are standardised using the fitting patients alone. The mean network minimises squared error. The
second network minimises squared error for $\log\{(y-\widehat\mu)^2+10^{-8}\}$; its prediction plus
$1.2704=-\mathrm{E}\log\chi^2_1$, halved and clipped to $[-5,5]$, estimates the log standard deviation. Both networks use Adam
with learning rate 0.001, weight decay 0.0001, batches of 1024 observations and at most 200 passes through the training data.
Training stops after 15 passes without an improvement of the validation loss exceeding $10^{-4}\max(1,\text{best loss})$, and
the best parameters are restored. Networks are refitted in every repetition; calibration and screened patients enter neither
fitting nor stopping.

\paragraph{Calibration and pairs.} Residuals are standardised by the fitted mean and standard deviation. The working
correlation is the median over calibration patients of the lag-one sample autocorrelation of the standardised residuals,
$\widehat\rho$, corrected to $\widehat\rho+(1+4\widehat\rho)/n$ with $n=24$ and truncated to $[-0.95,0.95]$. After AR(1)
prewhitening, the first stage of the paper, estimated from the calibration cohort, gives the first-stage pair of every screened
patient.

\paragraph{Procedures and signatures.} NS-GS is group SLOPE on the first-stage pairs with the BH penalties for the $\chi_2$
radius at the level $q$; NS-BH is the BH procedure at the level $q$ on the same radii. The raw effects of a screened patient
are the GLS level estimate $\widehat a_i$ and the median-normalised log-scale estimate
$\tfrac12\log\{Q_i/F^{-1}_{\chi^2_{\nu_i}}(1/2)\}$, computed from the prewhitened standardised residuals, with anchors zero.
NS-GS reports the raw effects multiplied by the ratio of the fitted to the observed radius of the pair, which is zero for a
patient that is not selected. NS-BH reports the raw effects of the patients it selects and zero for the others.

\paragraph{Summaries.} The loss of a repetition is the mean over screened patients of
$\mathcal I_i(\widehat a_i-a_i)^2+2\nu_i(\widehat c_i-c_i)^2$, with the true information; it is also averaged over the nonnull
and over the null patients. For repeatability, the networks and the covariates and offsets of the screened patients are kept,
the innovations of the screened patients and an independent calibration cohort are drawn again, and the working correlation and
the first stage are estimated again. Change is the mean of the same weighted squared difference between the two signatures of a
patient. Jaccard overlap is the number of patients selected in both draws divided by the number selected in either; it is not
defined when both selections are empty. Each innovation law has 300 repetitions, and a Monte Carlo standard error is the
standard deviation across repetitions divided by the square root of their number. The known population functions are evaluated
on the same observations, and their results are in the records.

""" + signature_full_table(A, 0.05) + "\n" + signature_full_table(A, 0.10) + r"""
\end{document}
"""
    return text


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="report_boundary_signatures")
    a = ap.parse_args(argv)
    out = Path(a.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    D = pd.read_csv(ROOT / "simulations/results/boundary_experiment/summary.csv")
    A = pd.read_csv(ROOT / "simulations/results/signature_experiment/summary.csv")
    keep = rbnd.ROOT
    try:
        rbnd.ROOT = out                               # rbnd.save writes to ROOT / "figures"
        rbnd.boundary_figure(D)
    finally:
        rbnd.ROOT = keep
    (out / "tab_task_directions.tex").write_text(rbnd.direction_table(D) + "\n")
    (out / "tab_signature_comparison.tex").write_text(signature_table(A) + "\n")
    all_cells(D).to_csv(out / "boundary_all_cells.csv", index=False)
    (out / "complete_tables.tex").write_text(complete_tables(D, A))
    n = numbers(D, A)
    (out / "numbers.json").write_text(json.dumps(n, indent=1) + "\n")
    print(json.dumps(n, indent=1))


if __name__ == "__main__":
    main()
