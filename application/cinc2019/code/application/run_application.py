"""Calibrated sparse patient signatures for an epoch table with fitted population functions.

Input: one CSV (or parquet) file with one row per epoch:

    split        int    split index (0-4); patients are disjoint within a split
    role         str    "train", "calibration" or "test"
    patient_id   str
    epoch        int    epoch order within the patient's index run
    y            float  response
    mu_hat       float  fitted population mean g_mu(x_it), from training patients only
    log_sd_hat   float  fitted population log SD g_sigma(x_it), from training patients only
    subgroup     str    (optional) subgroup for the scientific anchors

Only "calibration" and "test" rows are used here.  The networks are fitted
elsewhere on "train" rows (application/fit_population.py writes this file).
For each split, the procedure is:

  1. Estimate the AR(1) working correlation from calibration patients:
     the median lag-one autocorrelation of standardised residuals.
  2. First stage: fit the normal-score calibration (median location/scale and
     pooled shape) on calibration patients.
  3. Primary analysis: screen the test patients with joint group SLOPE on the
     first-stage (normal-score) pair at q = 0.05 (point null).
  4. Sensitivity analysis: fit the patient-level reference to the first-stage
     pairs of the calibration and test patients of the split
     (simulations/two_stage.py) and screen the two-stage pair.  It guards
     against patient-level baseline and dependence error.  With 24-epoch
     calibration series it was mildly anti-conservative in simulation when no
     patient was nonnull (paper, simulation section), which is why it is not
     the primary analysis here.
  5. Further secondary analyses: the analytic Gaussian calibration and
     tolerance-null radii; together with calibration diagnostics, including
     the fitted patient-level location and scale.

FDR is targeted separately in each split; its guarantee requires valid
null-tail calibration. Summaries pooled across splits are descriptive.

Output files, written to --out:

    patient_screening.csv      one row per screened (test) patient: the pairs of the
                               three calibrations, the selections, the tolerance
                               p-value, and the signature in effect units
    split_diagnostics.json     per split: working correlation, first-stage location
                               and scale, the fitted patient-level reference, residual
                               autocorrelations and discovery counts
    calibration_pairs.csv      first-stage and analytic pairs of the calibration patients
    calibration_quantiles.csv  quantiles of whitened residuals and of their normal
                               scores, for the quantile plots (no patient identifiers)
    discovery_curve.csv        number of discoveries at several nominal levels
                               (descriptive; the nominal level is Q_LEVEL)

    python application/run_application.py --data epochs_with_fits.csv --out application/results
    python application/run_application.py --synthetic-check --out /tmp/app_check

application/make_figures.py draws the figures from these files, and
application/README.md describes the whole workflow.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy import special, stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from simulations.calibrated_slope import group_slope, joint_bh_penalties   # noqa: E402
from simulations.simulation_base import (NormalScoreCalibration, chi_normal_score,  # noqa: E402
                                           exact_pairs, _prewhiten)
from simulations.two_stage import score_scale_pairs   # noqa: E402

# Default analysis constants; other values are given on the command line.
Q_LEVEL = 0.05
ANCHORS = {"a0": 0.0, "c0": 0.0}           # population-centred anchors (Section 2.2)
TOLERANCE = {"delta_a": 1.0, "delta_c": math.log(1.25)}   # one response unit; 25% SD change

# Descriptive outputs.  They do not enter any selection.
CURVE_LEVELS = (0.01, 0.05, 0.10, 0.20)     # nominal levels of the discovery curve
QUANTILE_GRID = np.linspace(-3.2, 3.2, 129)  # standard normal quantiles of the quantile plots
ACF_LAGS = 6


def _patients(df, role):
    sub = df[df.role == role].sort_values(["patient_id", "epoch"])
    out = []
    for pid, g in sub.groupby("patient_id", sort=True):
        out.append({"patient_id": pid, "y": g.y.to_numpy(float),
                    "mu": g.mu_hat.to_numpy(float), "sd": np.exp(g.log_sd_hat.to_numpy(float))})
    return out


def _rho_from_calibration(pats):
    ac = []
    for p in pats:
        r = (p["y"] - p["mu"]) / p["sd"]
        r = r - r.mean()
        if r.size > 3 and np.sum(r**2) > 0:
            ac.append(np.sum(r[1:] * r[:-1]) / np.sum(r**2))
    a = float(np.median(ac))
    n_bar = float(np.mean([p["y"].size for p in pats]))
    return min(0.95, max(-0.95, a + (1 + 4 * a) / n_bar))


def _whiten(p, rho):
    v = _prewhiten(((p["y"] - p["mu"] - ANCHORS["a0"]) / p["sd"])[None, :], rho)[0] * math.exp(-ANCHORS["c0"])
    w1 = _prewhiten((1.0 / p["sd"])[None, :], rho)[0]
    return v, w1


def _tolerance_pvalue(v, w1, n, delta_a, delta_c):
    """Tolerance-null p-value of the supplementary tolerance proposition, from whitened residuals.

    ``delta_a`` is the level tolerance in response units and ``delta_c`` the tolerance for the
    log standard deviation.  The whitened level direction ``w1`` carries the factor 1/sd, so
    ``proj / sqrt(info)`` is the generalised least-squares level estimate in response units and
    the tolerance needs no further standardisation.
    """
    info = np.sum(w1**2)
    b = w1 / math.sqrt(info)
    proj = float(b @ v)
    Q = float(v @ v - proj**2)
    nu = n - 1
    se = math.sqrt(Q / nu)
    t = (abs(proj) - delta_a * math.exp(-ANCHORS["c0"]) * math.sqrt(info)) / se
    pa = min(1.0, 2 * stats.t.sf(t, nu))
    pc = min(1.0, 2 * min(stats.chi2.sf(Q * math.exp(-2 * delta_c), nu),
                          stats.chi2.cdf(Q * math.exp(2 * delta_c), nu)))
    return min(1.0, 2 * min(pa, pc))


def _raw_effects(v, w1):
    """Unshrunken effect estimates relative to the anchors: level (response units) and log SD."""
    info = float(np.sum(w1**2))
    level = float(w1 @ v) / info
    Q = max(float(v @ v) - level**2 * info, np.finfo(float).tiny)
    log_sd = 0.5 * math.log(Q / stats.chi2.ppf(0.5, v.size - 1))
    return math.exp(ANCHORS["c0"]) * level, log_sd


def _shrink_factor(fit, pairs):
    radius = np.linalg.norm(pairs, axis=1)
    return np.linalg.norm(fit, axis=1) / np.maximum(radius, 1e-12)


def _mean_acf(series, lags=ACF_LAGS):
    """Mean over patients of the sample autocorrelations at lags 1..lags."""
    out = []
    for lag in range(1, lags + 1):
        values = []
        for r in series:
            r = r - r.mean()
            if r.size > lag + 2 and np.sum(r**2) > 0:
                values.append(np.sum(r[lag:] * r[:-lag]) / np.sum(r**2))
        out.append(float(np.mean(values)) if values else float("nan"))
    return out


def _quantile_rows(split, cohort, quantity, values):
    probs = special.ndtr(QUANTILE_GRID)
    emp = np.quantile(np.asarray(values, float), probs)
    return [{"split": int(split), "cohort": cohort, "quantity": quantity, "probability": float(p),
             "normal_quantile": float(z), "empirical_quantile": float(e)}
            for p, z, e in zip(probs, QUANTILE_GRID, emp)]


def screen_split(df, split, details=None):
    """Screen the test patients of one split.

    Returns the patient rows and the split diagnostics.  If ``details`` is a dict, the
    calibration pairs, quantile-plot rows and discovery-curve rows are added to it.
    """
    d = df[df.split == split]
    cal, test = _patients(d, "calibration"), _patients(d, "test")
    rho = _rho_from_calibration(cal)
    ns = NormalScoreCalibration([_whiten(p, rho)[0][None, :] for p in cal])
    rows = []
    za, zc, nza, nzc, tol, raw = [], [], [], [], [], []
    for p in test:
        v, w1 = _whiten(p, rho)
        a, c, _ = exact_pairs(v[None, :], w1[None, :])
        na, nc, _ = exact_pairs(ns.transform(v)[None, :], w1[None, :])
        za.append(a[0]); zc.append(c[0]); nza.append(na[0]); nzc.append(nc[0])
        tol.append(_tolerance_pvalue(v, w1, v.size, TOLERANCE["delta_a"], TOLERANCE["delta_c"]))
        raw.append(_raw_effects(v, w1))
    za, zc, nza, nzc, tol = map(np.asarray, (za, zc, nza, nzc, tol))
    raw = np.asarray(raw)
    m = len(test)
    lam = joint_bh_penalties(m, Q_LEVEL)
    # sensitivity analysis: patient-level reference from calibration and test first-stage pairs
    cal_pairs, cal_analytic = [], []
    for p in cal:
        v, w1 = _whiten(p, rho)
        ca, cc, _ = exact_pairs(ns.transform(v)[None, :], w1[None, :])
        cal_pairs.append((ca[0], cc[0]))
        aa, ac, _ = exact_pairs(v[None, :], w1[None, :])
        cal_analytic.append((aa[0], ac[0]))
    ts, reference = score_scale_pairs(np.asarray(cal_pairs), np.c_[nza, nzc])
    b_ts = group_slope(ts, lam)
    sel_ts = np.linalg.norm(b_ts, axis=1) > 0
    b_ns = group_slope(np.c_[nza, nzc], lam)
    b_an = group_slope(np.c_[za, zc], lam)
    r_tol = np.sqrt(-2 * np.log(np.clip(tol, 1e-300, 1)))
    b_tol = group_slope(np.c_[r_tol, np.zeros(m)], lam)
    sel_ns = np.linalg.norm(b_ns, axis=1) > 0
    f_ns, f_ts = _shrink_factor(b_ns, np.c_[nza, nzc]), _shrink_factor(b_ts, ts)
    for k, p in enumerate(test):
        rows.append({"split": int(split), "patient_id": p["patient_id"], "n_epochs": int(p["y"].size),
                     # primary analysis: first-stage (normal-score) pair
                     "Z_level_ns": float(nza[k]), "Z_scale_ns": float(nzc[k]),
                     "shrink_factor": float(f_ns[k]),
                     "selected_normal_score": bool(sel_ns[k]),
                     "larger_coordinate": "level" if abs(nza[k]) >= abs(nzc[k]) else "scale",
                     # sensitivity analysis: two-stage pair
                     "Z_level_ts": float(ts[k, 0]), "Z_scale_ts": float(ts[k, 1]),
                     "shrink_factor_two_stage": float(f_ts[k]),
                     "selected_two_stage": bool(sel_ts[k]),
                     "selected_analytic": bool(np.linalg.norm(b_an[k]) > 0),
                     "selected_tolerance": bool(b_tol[k, 0] > 0),
                     "Z_level_analytic": float(za[k]), "Z_scale_analytic": float(zc[k]),
                     "tolerance_p": float(tol[k]),
                     # unshrunken effect estimates relative to the anchors, and the reported
                     # signatures (radial shrinkage; zero unless the patient is selected)
                     "level_estimate": float(raw[k, 0]), "log_sd_estimate": float(raw[k, 1]),
                     "signature_level": float(f_ns[k] * raw[k, 0]),
                     "signature_log_sd": float(f_ns[k] * raw[k, 1]),
                     "signature_level_two_stage": float(f_ts[k] * raw[k, 0]),
                     "signature_log_sd_two_stage": float(f_ts[k] * raw[k, 1])})
    # calibration diagnostic: normal scores of calibration patients should look N(0,1)
    cal_white = [_whiten(p, rho)[0] for p in cal]
    test_white = [_whiten(p, rho)[0] for p in test]
    cal_scores = np.concatenate([ns.transform(v) for v in cal_white])
    test_scores = np.concatenate([ns.transform(v) for v in test_white])
    window = {f"ref_{end}_{name}": float(fit.get(end, float("nan")))
              for name, fit in zip(("a", "c"), reference.fits) for end in ("lo", "hi")}
    diag = {"split": int(split), "m_test": m, "n_calibration": len(cal), "rho_hat": rho,
            "location_hat": ns.beta, "scale_hat": ns.sigma,
            "calibration_normal_score_sd": float(np.std(cal_scores)),
            "test_normal_score_sd": float(np.std(test_scores)),
            **{k: float(v) for k, v in reference.summary().items()}, **window,
            "acf_standardised_residuals": _mean_acf([(p["y"] - p["mu"]) / p["sd"] for p in cal]),
            "acf_whitened_residuals": _mean_acf(cal_white),
            "discoveries_normal_score": int(sel_ns.sum()),
            "discoveries_two_stage": int(sel_ts.sum()),
            "discordant_normal_score_vs_two_stage": int((sel_ns != sel_ts).sum()),
            "discoveries_analytic": int(sum(r["selected_analytic"] for r in rows)),
            "discoveries_tolerance": int(sum(r["selected_tolerance"] for r in rows))}
    if details is not None:
        details.setdefault("calibration_pairs", []).extend(
            {"split": int(split), "patient_id": p["patient_id"], "n_epochs": int(p["y"].size),
             "Z_level_ns": float(ns_pair[0]), "Z_scale_ns": float(ns_pair[1]),
             "Z_level_analytic": float(an_pair[0]), "Z_scale_analytic": float(an_pair[1])}
            for p, ns_pair, an_pair in zip(cal, cal_pairs, cal_analytic))
        q_rows = details.setdefault("calibration_quantiles", [])
        q_rows += _quantile_rows(split, "calibration", "whitened_residual", np.concatenate(cal_white))
        q_rows += _quantile_rows(split, "calibration", "normal_score", cal_scores)
        q_rows += _quantile_rows(split, "test", "whitened_residual", np.concatenate(test_white))
        q_rows += _quantile_rows(split, "test", "normal_score", test_scores)
        curve = details.setdefault("discovery_curve", [])
        pairs = {"normal_score": np.c_[nza, nzc], "two_stage": ts, "analytic": np.c_[za, zc],
                 "tolerance": np.c_[r_tol, np.zeros(m)]}
        for q in CURVE_LEVELS:
            penalties = joint_bh_penalties(m, q)
            for name, pair in pairs.items():
                count = int((np.linalg.norm(group_slope(pair, penalties), axis=1) > 0).sum())
                curve.append({"split": int(split), "q": float(q), "analysis": name, "discoveries": count})
    return rows, diag


def synthetic_extract(seed=1):
    """A synthetic file in the expected format, for checking the pipeline only."""
    import pandas as pd
    rng = np.random.default_rng(seed)
    recs = []
    for split in range(2):
        for role, k in (("calibration", 168), ("test", 168)):
            for i in range(k):
                n = 24
                a = rng.normal(0, 0.8) if rng.random() < .1 else 0.0
                c = rng.normal(0, 0.4) if rng.random() < .1 else 0.0
                e = np.empty(n); e[0] = rng.standard_t(5) * math.sqrt(.6)
                for t in range(1, n):
                    e[t] = .3 * e[t - 1] + math.sqrt(1 - .09) * rng.standard_t(5) * math.sqrt(.6)
                mu = 95 + rng.normal(0, .5, n); sd = 1.2 * np.exp(rng.normal(0, .1, n))
                y = mu + a + sd * math.exp(c) * e
                for t in range(n):
                    recs.append((split, role, f"s{split}{role[0]}{i}", t, y[t], mu[t], math.log(sd[t])))
    return pd.DataFrame(recs, columns=["split", "role", "patient_id", "epoch", "y", "mu_hat", "log_sd_hat"])


def main():
    import pandas as pd
    global Q_LEVEL
    ap = argparse.ArgumentParser(description="Screen the test patients of each split (see the module docstring).")
    ap.add_argument("--data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--synthetic-check", action="store_true")
    ap.add_argument("--q", type=float, help="nominal FDR level; default: %g" % Q_LEVEL)
    ap.add_argument("--tolerance-level", type=float,
                    help="level tolerance in response units; default: %g" % TOLERANCE["delta_a"])
    ap.add_argument("--tolerance-sd-ratio", type=float,
                    help="tolerated ratio of residual SDs; default: %.2f" % math.exp(TOLERANCE["delta_c"]))
    a = ap.parse_args()
    # The options set the nominal level and the tolerances for a data set.
    if a.q is not None:
        if not 0 < a.q < 1:
            ap.error("--q must lie strictly between 0 and 1")
        Q_LEVEL = a.q
    if a.tolerance_level is not None:
        if a.tolerance_level < 0:
            ap.error("--tolerance-level must not be negative")
        TOLERANCE["delta_a"] = a.tolerance_level
    if a.tolerance_sd_ratio is not None:
        if a.tolerance_sd_ratio < 1:
            ap.error("--tolerance-sd-ratio must be at least 1")
        TOLERANCE["delta_c"] = math.log(a.tolerance_sd_ratio)
    if a.synthetic_check:
        df = synthetic_extract()
    elif a.data is None:
        ap.error("give --data or --synthetic-check")
    else:
        df = pd.read_parquet(a.data) if a.data.endswith(".parquet") else pd.read_csv(a.data)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    all_rows, diags, details = [], [], {}
    for split in sorted(df.split.unique()):
        rows, diag = screen_split(df, split, details)
        all_rows += rows; diags.append(diag)
    pd.DataFrame(all_rows).to_csv(out / "patient_screening.csv", index=False)
    for name, records in details.items():
        pd.DataFrame(records).to_csv(out / f"{name}.csv", index=False)
    (out / "split_diagnostics.json").write_text(json.dumps(
        {"synthetic_check": bool(a.synthetic_check), "q": Q_LEVEL, "anchors": ANCHORS,
         "tolerance": TOLERANCE, "splits": diags}, indent=2))
    print(json.dumps(diags, indent=2))


if __name__ == "__main__":
    main()
