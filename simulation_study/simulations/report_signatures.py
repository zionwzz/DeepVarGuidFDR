"""Table helpers and the table of the reported signatures, used by report_boundary_signatures.py."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from simulations import report_style as rsty


def row(df, cell, method, q=.05, baseline="known"):
    sub = df[(df.cell == cell)&(df.method == method)&np.isclose(df.q, q)&(df.baseline == baseline)]
    assert len(sub) == 1, (cell, method, q, baseline)
    return sub.iloc[0]

def value(r, field, percent=False, digits=3):
    x, se = r[field+"_mean"], r[field+"_mcse"]
    if pd.isna(x):
        return "--"
    fac = 100 if percent else 1
    def display(v):
        v *= fac
        if v != 0 and round(v, digits) == 0:
            threshold = 10**(-digits)
            return (f"$<{threshold:.{digits}f}$" if v > 0
                    else f"$>-{threshold:.{digits}f}$")
        return f"{v:.{digits}f}"
    return display(x)+" ("+display(se)+")"

def longtable(caption, headers, rows, colspec, label):
    head = " & ".join(headers)+r"\\"
    return "\n".join([
        r"\clearpage", r"\begingroup\setstretch{1.1}\footnotesize\setlength{\tabcolsep}{2.5pt}",
        r"\begin{longtable}{@{}"+colspec+r"@{}}",
        r"\caption{"+caption+r"}\label{"+label+r"}\\",
        r"\toprule", head, r"\midrule\endfirsthead",
        r"\multicolumn{"+str(len(headers))+r"}{l}{\textit{Continued}}\\",
        r"\toprule", head, r"\midrule\endhead",
        r"\bottomrule\endfoot",
        *[" & ".join(map(str, r))+r"\\" for r in rows],
        r"\end{longtable}\endgroup", ""])

def main_tables(A):
    rows = []
    for law in ("gauss", "t5"):
        for baseline in ("known", "learned"):
            cid = "A_silu64_"+law
            lab = ("Gaussian" if law == "gauss" else "$t_5$")+", "+baseline
            gs = row(A, cid, "NS-GS", baseline=baseline)
            bh = row(A, cid, "NS-BH", baseline=baseline)
            an = row(A, cid, "analytic-GS", baseline=baseline)
            rows.append(" & ".join([lab, value(an,"FDP",True,1),value(gs,"FDP",True,1),
                        value(bh,"FDP",True,1),value(gs,"power",True,1),value(bh,"power",True,1)])+r"\\")
    cap = (r"Experiment on reported signatures: 783 training, 168 calibration and 168 screening patients, "
           r"24 epochs each; $q=0.05$. FDR and power are percentages (Monte Carlo standard errors), "
           r"over 300 independent repetitions per innovation law. Known and learned population "
           r"functions are compared on the same observations; correlation is estimated for both. "
           r"The learned baseline uses two 64-unit SiLU hidden layers per network.")
    t1 = rsty._table(cap,"tab:application-simulation","rrrrr",
        [r" & \multicolumn{3}{c}{FDR} & \multicolumn{2}{c}{Power}\\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}",
         r"Law, baseline & Analytic GS & NS-GS & NS-BH & NS-GS & NS-BH\\"],rows)
    rows = []
    for law in ("gauss","t5"):
        for method in ("NS-GS","NS-BH"):
            r = row(A,"A_silu64_"+law,method,baseline="learned")
            rows.append(" & ".join([("Gaussian" if law=="gauss" else "$t_5$"),method,
                        value(r,"joint_mse"),value(r,"joint_mse_nonnull"),
                        value(r,"joint_mse_null"),value(r,"signature_variation"),
                        value(r,"jaccard",True,1)])+r"\\")
    cap = (r"Reported signatures at $q=0.05$: estimation error and repeatability, means (Monte Carlo standard "
           r"errors) over 300 repetitions. NS-GS is GS and NS-BH the BH procedure, both on the first-stage pairs; "
           r"NS-BH reports the raw estimates of the patients it selects. Loss is the mean of "
           r"$\mathcal I_i(\widehat a_i-a_i)^2+2\nu_i(\widehat c_i-c_i)^2$ over all, nonnull and null screening "
           r"patients. Change is the mean of the same weighted squared difference between the two signatures of a "
           r"patient when the innovations of the screening patients and the calibration cohort are drawn again, with "
           r"the networks and the covariates and offsets of the patients kept. Jaccard is the overlap (\%) of the "
           r"two selections, over the 298 or 299 repetitions in which at least one of them is not empty.")
    t2 = rsty._table(cap,"tab:signature-comparison","lrrrrr",
        [r"Law & Method & All loss & Nonnull loss & Null loss & Change & Jaccard\\"],rows,sep="2pt")
    return t1+"\n"+t2
