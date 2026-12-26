"""Step 4 of the CinC 2019 application: the sepsis label of selected and other patients.

The label took no part in the screen.  This is the only step that reads it.

Unit: a screened patient, counted once in its block.  Screened: in the screened cohort of at
least one of the five splits.  Selected: selected in at least one split in which the patient
was screened.  Sepsis: SepsisLabel equal to 1 in at least one hour of the patient's file.

Test: patients selected by the two-stage analysis
have sepsis more often than the other screened patients.  Statistic: the number of selected
patients with sepsis, summed over blocks.  Null distribution: the sum of independent
hypergeometric variables, one per block, given the numbers screened, selected and with
sepsis in the block.  One-sided level 0.025; all blocks first, then hospital system B alone,
then hospital system A alone, each only if every test before it succeeded.  Reported with
the tests: the conditional estimate of the common odds ratio and its exact 95% interval.
Secondary: the same with sepsis that begins after the 24-hour window
(patients whose first labelled hour lies in or before the window are left out).
Description: the same table for the first-stage selection.

    python application/cinc2019/outcome_test.py --work <work> --out <work>/pooled

Writes outcome_test.json, outcome_tables_by_block.csv, outcome_summary.csv and
fig11_outcomes (PDF and PNG), and adds the note on Figure 11 to figure_notes.md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.special import gammaln

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

ALPHA = 0.025          # one-sided
WINDOW = 24
DESIGN = "P-Resp"
ANALYSES = {           # key: (selection column, label, role, description)
    "two_stage": ("selected_two_stage", "sepsis_ever", "primary",
                  "two-stage analysis, sepsis at any hour"),
    "two_stage_onset_after_window": ("selected_two_stage", "sepsis_after_window", "secondary",
                                     "two-stage analysis, sepsis with onset after the window"),
    "first_stage": ("selected_normal_score", "sepsis_ever", "description",
                    "first-stage analysis, sepsis at any hour"),
}


# ---------------------------------------------------------------------------
# Exact test stratified by block
# ---------------------------------------------------------------------------

def _stratum(n, e, s, log_psi=0.0):
    lo, hi = max(0, s - (n - e)), min(s, e)
    x = np.arange(lo, hi + 1)
    logw = (gammaln(e + 1) - gammaln(x + 1) - gammaln(e - x + 1)
            + gammaln(n - e + 1) - gammaln(s - x + 1) - gammaln(n - e - s + x + 1) + x * log_psi)
    w = np.exp(logw - logw.max())
    return lo, w / w.sum()


def _total(tables, log_psi=0.0):
    lo, pmf = 0, np.array([1.0])
    for n, e, s, _ in tables:
        l, w = _stratum(n, e, s, log_psi)
        lo, pmf = lo + l, np.convolve(pmf, w)
    return lo, pmf


def stratified_exact(tables):
    """tables: (n screened, e with the event, s selected, x selected with the event), one per block.

    Returns the one-sided exact p-value for more events among the selected, the conditional
    estimate of the common odds ratio and its exact 95% interval (two one-sided 2.5% tests).
    """
    tables = [tuple(int(v) for v in t) for t in tables]
    t_obs = sum(t[3] for t in tables)
    lo, pmf = _total(tables)
    hi = lo + pmf.size - 1
    support = np.arange(lo, hi + 1)
    upper = lambda lp: float(_total(tables, lp)[1][t_obs - lo:].sum())
    lower = lambda lp: float(_total(tables, lp)[1][:t_obs - lo + 1].sum())
    mean = lambda lp: float((_total(tables, lp)[1] * support).sum())
    out = {"selected": sum(t[2] for t in tables), "selected_with_event": t_obs,
           "others": sum(t[0] - t[2] for t in tables), "others_with_event": sum(t[1] - t[3] for t in tables),
           "expected_under_null": float((pmf * support).sum()), "p_one_sided": float(pmf[t_obs - lo:].sum()),
           "blocks": len(tables)}
    if lo == hi:                                   # nothing can vary: no selected patient, or no event
        return {**out, "odds_ratio": float("nan"), "or_lower": float("nan"), "or_upper": float("nan")}
    B = 40.0
    out["odds_ratio"] = 0.0 if t_obs == lo else float("inf") if t_obs == hi else float(np.exp(optimize.brentq(lambda lp: mean(lp) - t_obs, -B, B)))
    out["or_lower"] = 0.0 if t_obs == lo else float(np.exp(optimize.brentq(lambda lp: upper(lp) - 0.025, -B, B)))
    out["or_upper"] = float("inf") if t_obs == hi else float(np.exp(optimize.brentq(lambda lp: lower(lp) - 0.025, -B, B)))
    return out


def self_test():
    from itertools import product
    rng = np.random.default_rng(5)
    for _ in range(200):                                                     # one block: Fisher's exact test
        n = int(rng.integers(8, 60)); e = int(rng.integers(1, n)); s = int(rng.integers(1, n))
        x = int(rng.integers(max(0, s - (n - e)), min(s, e) + 1))
        table = [[x, s - x], [e - x, n - e - s + x]]
        r = stratified_exact([(n, e, s, x)])
        assert abs(r["p_one_sided"] - stats.fisher_exact(table, alternative="greater")[1]) < 1e-10
        ref = stats.contingency.odds_ratio(table, kind="conditional")
        if np.isfinite(ref.statistic) and ref.statistic > 0 and np.isfinite(r["odds_ratio"]) and r["odds_ratio"] > 0:
            assert abs(np.log(r["odds_ratio"]) - np.log(ref.statistic)) < 1e-5
    for _ in range(50):                                                      # three blocks: enumeration
        tabs = []
        for _ in range(3):
            n = int(rng.integers(6, 14)); e = int(rng.integers(1, n)); s = int(rng.integers(0, n))
            tabs.append((n, e, s, int(rng.integers(max(0, s - (n - e)), min(s, e) + 1))))
        t_obs, p = sum(t[3] for t in tabs), 0.0
        for xs in product(*[range(max(0, s - (n - e)), min(s, e) + 1) for n, e, s, _ in tabs]):
            if sum(xs) >= t_obs:
                p += float(np.prod([stats.hypergeom.pmf(x, n, e, s) for x, (n, e, s, _) in zip(xs, tabs)]))
        assert abs(stratified_exact(tabs)["p_one_sided"] - p) < 1e-10
    print("outcome_test self-test passed")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def patients_once(work):
    """One row per screened patient: block, hospital system, selections in any split, labels."""
    manifest = pd.read_csv(work / "blocks_manifest.csv")
    rows = []
    for block, hospital in zip(manifest.block, manifest.hospital):
        screen = pd.read_csv(work / "blocks" / block / "runs" / DESIGN / "results" / "patient_screening.csv")
        once = screen.groupby("patient_id")[["selected_normal_score", "selected_two_stage"]].max().astype(bool).reset_index()
        info = pd.read_csv(work / "patients" / f"{hospital}.csv")
        once = once.merge(info[["patient_id", "run_first_hour", "sepsis_ever", "first_label_hour"]],
                          on="patient_id", how="left", validate="one_to_one")
        if once.sepsis_ever.isna().any():
            raise SystemExit(f"block {block}: a screened patient has no label row")
        once.insert(0, "hospital", hospital); once.insert(0, "block", block)
        rows.append(once)
    d = pd.concat(rows, ignore_index=True)
    later = (d.sepsis_ever == 1) & (d.first_label_hour > d.run_first_hour + WINDOW - 1)
    d["sepsis_after_window"] = np.where((d.sepsis_ever == 0) | later, later.astype(float), np.nan)
    return d


def block_tables(d, column, label):
    d = d.dropna(subset=[label])
    out = {}
    for block, g in d.groupby("block", sort=False):
        event, sel = g[label].astype(bool), g[column].astype(bool)
        out[block] = (len(g), int(event.sum()), int(sel.sum()), int((sel & event).sum()))
    return out


def exact_interval(x, n):
    """Clopper-Pearson 95% interval of a proportion."""
    lo = 0.0 if x == 0 else float(stats.beta.ppf(0.025, x, n - x + 1))
    hi = 1.0 if x == n else float(stats.beta.ppf(0.975, x + 1, n - x))
    return lo, hi


# ---------------------------------------------------------------------------
# Figure 11
# ---------------------------------------------------------------------------

def fig_outcomes(summary, results, out):
    import make_figures as mf
    import matplotlib.pyplot as plt
    mf.style()
    rows = [("All screened patients", "all", "all", mf.INK2),
            ("First stage: selected", "first_stage", "selected", mf.COLOR["normal_score"]),
            ("First stage: not selected", "first_stage", "others", mf.INK2),
            ("Two-stage: selected", "two_stage", "selected", mf.COLOR["two_stage"]),
            ("Two-stage: not selected", "two_stage", "others", mf.INK2)]
    panels = [("all", "Both hospital systems"), ("A", "Hospital system A"), ("B", "Hospital system B")]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), sharex=True, sharey=True)
    top = 0.0
    for ax, (scope, title) in zip(axes, panels):
        s = summary[summary.scope == scope].set_index(["analysis", "group"])
        for k, (label, analysis, group, colour) in enumerate(rows):
            r = s.loc[(analysis, group)]
            y = len(rows) - 1 - k
            ax.plot([100 * r.lower, 100 * r.upper], [y, y], color=colour, lw=1.6, solid_capstyle="butt", zorder=2)
            ax.plot([100 * r.proportion], [y], marker="o", ms=6.5, color=colour, mec="white", mew=1.0, zorder=3)
            ax.annotate(f"{int(r.with_sepsis)}/{int(r.patients)}", (100 * r.upper, y), xytext=(5, 0),
                        textcoords="offset points", va="center", fontsize=7.5, color=mf.INK2)
            top = max(top, 100 * r.upper)
        ax.set_title(title, loc="left")
        ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1])
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.grid(True, axis="x"); ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Patients with sepsis (%)")
    axes[0].set_xlim(0, 1.32 * top)
    fig.tight_layout()
    return mf.save(fig, out, "fig11_outcomes")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--work")
    ap.add_argument("--out")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    work, out = Path(a.work), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d = patients_once(work)
    hospitals = sorted(d.hospital.unique())
    results, by_block, summary = {}, [], []
    for key, (column, label, role, text) in ANALYSES.items():
        tables = block_tables(d, column, label)
        hospital_of = dict(zip(d.block, d.hospital))
        for block, (n, e, s, x) in tables.items():
            by_block.append({"analysis": key, "block": block, "hospital": hospital_of[block], "screened": n,
                             "with_sepsis": e, "selected": s, "selected_with_sepsis": x})
        r = {"selection": column, "label": label, "role": role, "description": text,
             "all": stratified_exact(list(tables.values()))}
        for h in hospitals:
            r[f"hospital_{h}"] = stratified_exact([t for b, t in tables.items() if hospital_of[b] == h])
        results[key] = r
        for scope in ["all", *hospitals]:
            t = r["all"] if scope == "all" else r[f"hospital_{scope}"]
            for group, x, n in (("selected", t["selected_with_event"], t["selected"]),
                                ("others", t["others_with_event"], t["others"])):
                lo, hi = exact_interval(x, n) if n else (float("nan"), float("nan"))
                summary.append({"analysis": key, "scope": scope, "group": group, "patients": n, "with_sepsis": x,
                                "proportion": x / n if n else float("nan"), "lower": lo, "upper": hi})
    for scope in ["all", *hospitals]:                                  # all screened patients, for reference
        g = d if scope == "all" else d[d.hospital == scope]
        x, n = int(g.sepsis_ever.sum()), len(g)
        lo, hi = exact_interval(x, n)
        summary.append({"analysis": "all", "scope": scope, "group": "all", "patients": n, "with_sepsis": x,
                        "proportion": x / n, "lower": lo, "upper": hi})
    p = results["two_stage"]
    sequence, still = [], True
    for name, key in [("all blocks", "all")] + [(f"hospital system {h} alone", f"hospital_{h}") for h in ("B", "A") if f"hospital_{h}" in p]:
        ok = bool(still and p[key]["p_one_sided"] <= ALPHA)
        sequence.append({"test": name, "p_one_sided": p[key]["p_one_sided"], "tested": bool(still), "succeeded": ok})
        still = ok
    results["fixed_sequence"] = sequence
    results["screened_patients"] = {"all": len(d), **{h: int((d.hospital == h).sum()) for h in hospitals}}
    (out / "outcome_test.json").write_text(json.dumps(results, indent=2))
    pd.DataFrame(by_block).to_csv(out / "outcome_tables_by_block.csv", index=False)
    summary = pd.DataFrame(summary)
    summary.to_csv(out / "outcome_summary.csv", index=False)
    name = fig_outcomes(summary, results, out)
    t, f = results["two_stage"]["all"], results["first_stage"]["all"]
    w = results["two_stage_onset_after_window"]["all"]
    line = lambda r: f"{r['selected_with_event']} of {r['selected']} selected patients against {r['others_with_event']} of {r['others']} others"
    odds = lambda r: f"odds ratio {r['odds_ratio']:.2f} ({r['or_lower']:.2f} to {r['or_upper']:.2f})"
    note = [
        "", "## Outcome", "",
        f"- **Figure 11** ({name}). Patients with the sepsis label among selected and other screened patients, with exact "
        f"95% intervals; a patient is counted once and is selected if selected in at least one split in which it was "
        f"screened. Two-stage analysis (test): {line(t)}; {t['expected_under_null']:.2f} expected under the "
        f"null; exact p stratified by block {t['p_one_sided']:.4f} (one-sided); {odds(t)}. "
        + " ".join(f"{s['test'][0].upper() + s['test'][1:]}: p = {s['p_one_sided']:.2g}, "
                   + ("succeeded." if s["succeeded"] else "not tested, an earlier test of the sequence failed." if not s["tested"] else "failed.")
                   for s in sequence)
        + f" Onset after the window (secondary): {line(w)}; p = {w['p_one_sided']:.4f}; {odds(w)}. "
        f"First stage (description): {line(f)}; {odds(f)}. "
        "The label took no part in the screen and does not validate its error rate.",
    ]
    notes = out / "figure_notes.md"
    if notes.exists():
        kept = notes.read_text().split("\n## Outcome")[0].rstrip("\n")
        notes.write_text(kept + "\n" + "\n".join(note) + "\n")
    for key in ANALYSES:
        r = results[key]["all"]
        print(f"{key:30s} {line(r)}; p = {r['p_one_sided']:.4g}; {odds(r)}")
    print(json.dumps(sequence, indent=1))


if __name__ == "__main__":
    main()
