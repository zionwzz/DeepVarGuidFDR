"""Numerical check: how the interpolated empirical reference law moves the patient pair.

Supplementary Section S2 gives a first-order calculation.  Relative to the pair
computed with the limit of the reference law, the first-stage pair of a null
patient is moved by an amount that is common to the null patients of a screening
cohort and of order (n / N_pool)^(1/2), where n is the number of screening epochs
and N_pool the number of pooled calibration residuals, plus a patient-specific
remainder of order N_pool^(-1/2).  This script checks those orders with the
implemented calibration (simulation_base.NormalScoreCalibration).

Every epoch of every patient is an independent draw from the innovation law,
with known population functions and no serial dependence, so the only source of
error is the estimated reference law.  For each setting and each of COHORTS
independent calibration cohorts, PATIENTS null screening patients are scored
three times: with the implemented first stage; with the same first stage fitted
to LIMIT_PATIENTS calibration patients of the same length, which stands for the
limit of the reference law; and with the known innovation law.

Columns of the output (one row per setting):
  shift_sd_level, shift_sd_scale     standard deviation, across calibration cohorts,
                                     of the mean difference from the limit pair
  predicted_shift                    (n / N_pool)^(1/2)
  shift_ratio_level, _scale          shift_sd / predicted_shift
  remainder_sd_level, _scale         mean within-cohort standard deviation of the
                                     difference from the limit pair
  remainder_ratio_level, _scale      remainder_sd * N_pool^(1/2)
  law_bias_level, law_bias_scale     mean difference from the pair computed with the
                                     innovation law
  law_sd_level, law_sd_scale         mean within-cohort standard deviation of that
                                     difference; it does not vanish as the number of
                                     calibration patients grows, because the pooled law
                                     of patient-standardised residuals differs from the
                                     innovation law when calibration series are short

It writes simulations/results/reference_law_shift.csv, or the file given by --output,
and takes about nine minutes on one core.

    python3 -m simulations.check_reference_law_shift
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np
from scipy import special, stats

from simulations.simulation_base import NormalScoreCalibration, exact_pairs

SEED = 20261121
COHORTS = 200
PATIENTS = 2000
LIMIT_PATIENTS = 20000
# (calibration patients, calibration epochs, screening epochs)
SETTINGS = [(200, 240, 24), (200, 240, 100), (200, 100, 100), (800, 100, 100), (200, 100, 400), (168, 24, 24),
            (672, 24, 24)]
LAWS = ("gauss", "t5")
OUT = Path(__file__).resolve().parent / "results" / "reference_law_shift.csv"
_T5_SCALE = math.sqrt(5 / 3)          # a t_5 variable divided by this has unit variance


def draw(rng, law, size):
    if law == "gauss":
        return rng.standard_normal(size)
    return rng.standard_t(5, size) / _T5_SCALE


def known_law_scores(law, x):
    """Normal scores under the innovation law itself."""
    if law == "gauss":
        return x
    return special.ndtri(stats.t.cdf(x * _T5_SCALE, 5))


def run(law, n_cal_patients, n_cal_epochs, n_epochs, rng):
    level = np.ones((PATIENTS, n_epochs))          # constant level direction: independent epochs
    limit = NormalScoreCalibration([draw(rng, law, (LIMIT_PATIENTS, n_cal_epochs))])
    means, sds, law_means, law_sds = [], [], [], []
    for _ in range(COHORTS):
        calibration = NormalScoreCalibration([draw(rng, law, (n_cal_patients, n_cal_epochs))])
        x = draw(rng, law, (PATIENTS, n_epochs))
        za, zc, _ = exact_pairs(calibration.transform(x), level)
        la, lc, _ = exact_pairs(limit.transform(x), level)
        oa, oc, _ = exact_pairs(known_law_scores(law, x), level)
        difference = np.c_[za - la, zc - lc]
        means.append(difference.mean(0))
        sds.append(difference.std(0))
        from_law = np.c_[za - oa, zc - oc]
        law_means.append(from_law.mean(0))
        law_sds.append(from_law.std(0))
    means, sds, law_means, law_sds = map(np.array, (means, sds, law_means, law_sds))
    n_pool = n_cal_patients * n_cal_epochs
    predicted = math.sqrt(n_epochs / n_pool)
    shift, remainder = means.std(0, ddof=1), sds.mean(0)
    return {"law": law, "calibration_patients": n_cal_patients, "calibration_epochs": n_cal_epochs,
            "screening_epochs": n_epochs, "cohorts": COHORTS, "patients_per_cohort": PATIENTS,
            "shift_sd_level": shift[0], "shift_sd_scale": shift[1], "predicted_shift": predicted,
            "shift_ratio_level": shift[0] / predicted, "shift_ratio_scale": shift[1] / predicted,
            "remainder_sd_level": remainder[0], "remainder_sd_scale": remainder[1],
            "remainder_ratio_level": remainder[0] * math.sqrt(n_pool),
            "remainder_ratio_scale": remainder[1] * math.sqrt(n_pool),
            "law_bias_level": law_means[:, 0].mean(), "law_bias_scale": law_means[:, 1].mean(),
            "law_sd_level": law_sds[:, 0].mean(), "law_sd_scale": law_sds[:, 1].mean()}


def main():
    parser = argparse.ArgumentParser(description="Numerical check of the shift caused by the empirical reference law.")
    parser.add_argument("--output", type=Path, default=OUT, help="CSV file to write (default: %(default)s)")
    out = parser.parse_args().output
    rows = []
    for a, law in enumerate(LAWS):
        for b, setting in enumerate(SETTINGS):
            rows.append(run(law, *setting, np.random.default_rng([SEED, a, b])))
            r = rows[-1]
            print(f"{law:5s} N={r['calibration_patients']:4d} n_cal={r['calibration_epochs']:4d} "
                  f"n={r['screening_epochs']:4d}  shift sd {r['shift_sd_level']:.3f} {r['shift_sd_scale']:.3f} "
                  f"(ratio {r['shift_ratio_level']:.2f} {r['shift_ratio_scale']:.2f})  "
                  f"remainder sd {r['remainder_sd_level']:.4f} {r['remainder_sd_scale']:.4f} "
                  f"(ratio {r['remainder_ratio_level']:.1f} {r['remainder_ratio_scale']:.1f})  "
                  f"from the innovation law: bias {r['law_bias_level']:+.3f} {r['law_bias_scale']:+.3f}, "
                  f"sd {r['law_sd_level']:.3f} {r['law_sd_scale']:.3f}", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    shift = [r[k] for r in rows for k in ("shift_ratio_level", "shift_ratio_scale")]
    remainder = [r[k] for r in rows for k in ("remainder_ratio_level", "remainder_ratio_scale")]
    print(f"shift standard deviation relative to (n/N_pool)^(1/2): {min(shift):.2f} to {max(shift):.2f}")
    print(f"remainder standard deviation relative to N_pool^(-1/2): {min(remainder):.1f} to {max(remainder):.1f}")
    print("wrote", out)


if __name__ == "__main__":
    main()
