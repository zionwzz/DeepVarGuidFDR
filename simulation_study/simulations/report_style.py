"""Figure style and the LaTeX table helper of the report scripts."""
from __future__ import annotations


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COL = {"GS-analytic": "#2a78d6", "EN-GS": "#1baf7a", "NS-GS": "#eb6834",
       "Union-SLOPE": "#8a8984"}
MK = {"GS-analytic": "o", "EN-GS": "^", "NS-GS": "s", "Union-SLOPE": "v"}
COL["NS-BH"] = "#6f55a3"
MK["NS-BH"] = "D"


def _table(caption, label, colspec, header, rows, size=r"\footnotesize", sep="3pt", first="X"):
    if first == "X":
        begin = r"\begin{tabularx}{\textwidth}{@{}>{\raggedright\arraybackslash}X%s@{}}" % colspec
        end = r"\end{tabularx}"
    else:
        begin = r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}%s%s@{}}" % (first, colspec)
        end = r"\end{tabular*}"
    return "\n".join([r"\begin{table}[p]", r"\centering", r"\caption{%s}" % caption, r"\label{%s}" % label,
                      r"\setstretch{1.25}\setlength{\tabcolsep}{%s}%s" % (sep, size), begin,
                      r"\toprule", *header, r"\midrule", *rows, r"\bottomrule", end, r"\end{table}", ""])


def _style():
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#8a8984", "xtick.color": "#52514e", "ytick.color": "#52514e"})
