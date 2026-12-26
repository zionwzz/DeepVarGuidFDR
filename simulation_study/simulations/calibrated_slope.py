"""Calibrated scalar and joint-patient SLOPE for the Gaussian GLS benchmark.

It implements the exact Gaussian benchmark, not a claim that estimated neural
means or working covariance matrices are exact. The supplied covariance shape
is D R D; the patient's full covariance is exp(2 c) D R D. Conditional
independence across patients and fixed scientific anchors are assumptions of
the support-FDR theorem.

Only NumPy and SciPy are required. No random simulation is run on import.
Group-SLOPE coefficients are calibrated evidence. Effects are reported in
physical units by radial shrinkage of the unshrunken estimates: the reported
signature is nonzero exactly for the selected patients, and the unshrunken
estimates are returned for every patient.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import linalg, optimize, special, stats


FloatArray = NDArray[np.float64]
_LOG2 = math.log(2.0)
_LOG_HALF = -_LOG2
_LOG_MAX = math.log(np.finfo(float).max)
_EPS = np.finfo(float).eps
_FPMIN = np.finfo(float).tiny / _EPS


def _vector(value: ArrayLike, name: str) -> FloatArray:
    result = np.asarray(value, dtype=float)
    if result.ndim != 1 or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be a finite one-dimensional array")
    return result


def _penalties(value: ArrayLike, size: int) -> FloatArray:
    result = _vector(value, "penalties")
    if len(result) != size:
        raise ValueError("penalties must have one entry per patient")
    if np.any(result < 0) or np.any(np.diff(result) > 0):
        raise ValueError("penalties must be nonnegative and nonincreasing")
    return result


def _df(value: float) -> float:
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError("degrees of freedom must be finite and positive")
    return result


def _mq(m: int, q: float) -> tuple[int, float]:
    if isinstance(m, bool) or int(m) != m or m < 1:
        raise ValueError("m must be a positive integer")
    q = float(q)
    if not math.isfinite(q) or not 0 < q < 1:
        raise ValueError("q must lie strictly between zero and one")
    return int(m), q


def decreasing_isotonic(
    values: ArrayLike, *, nonnegative: bool = False
) -> FloatArray:
    """Project onto decreasing sequences by pool-adjacent-violators.

    Equal observation weights are used. Setting nonnegative=True also imposes
    the lower bound zero. Input order is retained; this routine does not sort.
    The cost is linear in the number of entries.
    """
    values = _vector(values, "values")
    totals: list[float] = []
    sizes: list[int] = []
    for value in values:
        totals.append(float(value))
        sizes.append(1)
        while (
            len(totals) > 1
            and totals[-2] / sizes[-2] < totals[-1] / sizes[-1]
        ):
            right_total, right_size = totals.pop(), sizes.pop()
            left_total, left_size = totals.pop(), sizes.pop()
            totals.append(left_total + right_total)
            sizes.append(left_size + right_size)
    means = np.divide(
        np.asarray(totals, dtype=float), np.asarray(sizes, dtype=float)
    )
    result = np.repeat(means, sizes)
    return np.maximum(result, 0.0) if nonnegative else result


def slope_prox(values: ArrayLike, penalties: ArrayLike) -> FloatArray:
    """Solve identity-design SLOPE, preserving the original ordering/signs."""
    values = _vector(values, "values")
    penalties = _penalties(penalties, len(values))
    order = np.argsort(-np.abs(values), kind="stable")
    sorted_fit = decreasing_isotonic(
        np.abs(values)[order] - penalties, nonnegative=True
    )
    result = np.zeros_like(values)
    result[order] = sorted_fit * np.sign(values[order])
    return result


def slope_support_size(values: ArrayLike, penalties: ArrayLike) -> int:
    """Return the first maximizer of cumulative sorted excess.

    In exact arithmetic this is the support size of slope_prox. Ties in
    cumulative excess use the first maximizer, as required by the theorem.
    """
    values = _vector(values, "values")
    penalties = _penalties(penalties, len(values))
    cumulative = np.concatenate(
        ([0.0], np.cumsum(np.sort(np.abs(values))[::-1] - penalties))
    )
    return int(np.argmax(cumulative))


def normal_bh_penalties(m: int, q: float) -> FloatArray:
    """Two-sided standard-normal BH critical values for scalar SLOPE."""
    m, q = _mq(m, q)
    log_tail = (
        math.log(q) + np.log(np.arange(1, m + 1)) - math.log(m) - _LOG2
    )
    return -special.ndtri_exp(log_tail)


def joint_bh_penalties(m: int, q: float) -> FloatArray:
    """Chi(2) critical values for the joint two-coordinate patient groups."""
    m, q = _mq(m, q)
    return np.sqrt(
        2.0 * (np.log(m / np.arange(1, m + 1, dtype=float)) - math.log(q))
    )


def group_slope(evidence: ArrayLike, penalties: ArrayLike) -> FloatArray:
    """Solve identity-design group SLOPE by radial reduction.

    Rows are patients; columns are calibrated evidence coordinates. The
    penalty sequence must be supplied for the intended null radius law.
    No independence between columns is assumed by the optimizer; calibration
    of that radius law is a separate statistical requirement.
    """
    evidence = np.asarray(evidence, dtype=float)
    if (
        evidence.ndim != 2
        or evidence.shape[1] == 0
        or not np.all(np.isfinite(evidence))
    ):
        raise ValueError("evidence must be a finite matrix with nonempty rows")
    penalties = _penalties(penalties, len(evidence))
    radii = np.hypot.reduce(evidence, axis=1)
    fitted_radii = slope_prox(radii, penalties)
    factors = np.divide(
        fitted_radii, radii, out=np.zeros_like(radii), where=radii > 0
    )
    return evidence * factors[:, None]


def _log1mexp(log_p: float) -> float:
    """Compute log(1-exp(log_p)) for log_p <= 0."""
    if log_p >= 0:
        return -math.inf
    if log_p < _LOG_HALF:
        return math.log1p(-math.exp(log_p))
    return math.log(-math.expm1(log_p))


def _gamma_logtails(log_x: float, shape: float) -> tuple[float, float]:
    """Log regularized incomplete-gamma tails, retaining underflowed tails.

    SciPy supplies the ordinary region. For underflow, the lower-tail positive
    series and upper-tail continued fraction are evaluated after extracting
    the logarithmic exponential factor. Here x is the gamma argument, not a
    chi-square observation.
    """
    if log_x > _LOG_MAX:
        return 0.0, -math.inf
    x = math.exp(log_x)
    p = float(special.gammainc(shape, x))
    q = float(special.gammaincc(shape, x))
    if p > 0 and q > 0:
        if p <= 0.5:
            log_p = math.log(p)
            return log_p, _log1mexp(log_p)
        log_q = math.log(q)
        return _log1mexp(log_q), log_q
    if p == 0:
        term = total = 1.0
        for k in range(1, 100001):
            term *= x / (shape + k)
            total += term
            if term <= 4 * _EPS * total:
                break
        else:
            raise ArithmeticError("incomplete-gamma lower series did not converge")
        log_p = (
            shape * log_x - x - special.gammaln(shape + 1.0)
            + math.log(total)
        )
        return float(log_p), _log1mexp(float(log_p))
    # Upper-tail continued fraction for Q(shape, x).
    b = x + 1.0 - shape
    c = 1.0 / _FPMIN
    d = 1.0 / b
    h = d
    for k in range(1, 100001):
        an = -k * (k - shape)
        b += 2.0
        d = an * d + b
        if abs(d) < _FPMIN:
            d = math.copysign(_FPMIN, d)
        c = b + an / c
        if abs(c) < _FPMIN:
            c = math.copysign(_FPMIN, c)
        d = 1.0 / d
        change = d * c
        h *= change
        if abs(change - 1.0) <= 4 * _EPS:
            break
    else:
        raise ArithmeticError("incomplete-gamma upper fraction did not converge")
    log_q = -x + shape * log_x - special.gammaln(shape) + math.log(h)
    return _log1mexp(float(log_q)), float(log_q)


def chi_square_normal_score(
    value: float, df: float, *, log_value: bool = False
) -> float:
    """Return Phi^{-1}(F_chi-square(df)(value)) without CDF cancellation.

    A scalar known df is required. Pass log_value=True when value contains
    the logarithm of a positive chi-square statistic; this also handles
    statistics below the smallest positive floating-point number.
    """
    df = _df(df)
    value = float(value)
    if not math.isfinite(value) or (not log_value and value <= 0):
        raise ValueError("the statistic must be positive and finite")
    log_chi = value if log_value else math.log(value)
    log_p, log_q = _gamma_logtails(log_chi - _LOG2, df / 2.0)
    if log_p <= _LOG_HALF:
        return float(special.ndtri_exp(log_p))
    return float(-special.ndtri_exp(log_q))


def _beta_fraction(a: float, b: float, x: float) -> float:
    """Continued fraction needed only after a Student tail underflows."""
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < _FPMIN:
        d = math.copysign(_FPMIN, d)
    d = 1.0 / d
    h = d
    for k in range(1, 100001):
        k2 = 2 * k
        for aa in (
            k * (b - k) * x / ((qam + k2) * (a + k2)),
            -(a + k) * (qab + k) * x / ((a + k2) * (qap + k2)),
        ):
            d = 1.0 + aa * d
            if abs(d) < _FPMIN:
                d = math.copysign(_FPMIN, d)
            c = 1.0 + aa / c
            if abs(c) < _FPMIN:
                c = math.copysign(_FPMIN, c)
            d = 1.0 / d
            change = d * c
            h *= change
        if abs(change - 1.0) <= 4 * _EPS:
            return h
    raise ArithmeticError("incomplete-beta fraction did not converge")


def student_normal_score(value: float, df: float) -> float:
    """Return the exact Student-to-normal PIT using a stable small tail."""
    df = _df(df)
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("the Student statistic must be finite")
    if value == 0:
        return 0.0
    absolute = abs(value)
    log_tail = float(stats.t.logsf(absolute, df))
    if not math.isfinite(log_tail):
        log_df = math.log(df)
        log_square = 2.0 * math.log(absolute)
        denominator = float(np.logaddexp(log_df, log_square))
        log_x = log_df - denominator
        log_one_minus_x = log_square - denominator
        x = math.exp(log_x)
        a, b = df / 2.0, 0.5
        fraction = _beta_fraction(a, b, x)
        log_tail = (
            -_LOG2 + a * log_x + b * log_one_minus_x
            - special.betaln(a, b) + math.log(fraction) - math.log(a)
        )
    magnitude = float(-special.ndtri_exp(log_tail))
    return math.copysign(magnitude, value)


def chi_square_log_quantile_from_normal(value: float, df: float) -> float:
    """Return log(F_chi-square(df)^{-1}(Phi(value))) in extreme tails."""
    df = _df(df)
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("the normal coordinate must be finite")
    lower = value <= 0
    log_tail = float(special.log_ndtr(value if lower else -value))
    tail = math.exp(log_tail)
    if tail > 0:
        quantile = (
            float(stats.chi2.ppf(tail, df))
            if lower else float(stats.chi2.isf(tail, df))
        )
        if math.isfinite(quantile) and quantile > 0:
            return math.log(quantile)

    def residual(log_quantile: float) -> float:
        lp, lq = _gamma_logtails(log_quantile - _LOG2, df / 2.0)
        return lp - log_tail if lower else log_tail - lq

    center = math.log(df)
    lo, hi = center - 1.0, center + 1.0
    step = 2.0
    while residual(lo) > 0:
        lo -= step
        step *= 2.0
    step = 2.0
    while residual(hi) < 0:
        hi += step
        step *= 2.0
    return float(optimize.brentq(residual, lo, hi, xtol=1e-12, rtol=8 * _EPS))


@dataclass(frozen=True)
class GaussianGLSPivots:
    """One patient's exact-model statistics; c is log standard deviation."""

    n: int
    df: int
    information: float
    location_hat: float
    residual_quadratic: float
    level_student: float
    level_z: float
    scale_z: float
    joint_z: FloatArray
    joint_log_pvalue: float
    location_anchor: float
    log_scale_anchor: float


def gaussian_gls_pivots(
    response: ArrayLike,
    baseline_mean: ArrayLike,
    covariance_shape: ArrayLike,
    *,
    location_anchor: float = 0.0,
    log_scale_anchor: float = 0.0,
) -> GaussianGLSPivots:
    """Compute exact Gaussian GLS coordinate and joint-patient pivots.

    covariance_shape is the supplied D R D, excluding exp(2*c). baseline_mean
    is the supplied population mean, scalar or one value per observation.
    Both anchors are scalar constants for this patient. Exact calibration
    requires these inputs to specify the correct null conditional model.
    Estimated inputs require the separate nuisance-transfer assumptions.

    The coordinate level statistic uses a Student denominator and is valid
    under an unknown patient scale. The joint level coordinate uses the scale
    anchor and is valid for the joint null. These are different statistics.
    """
    y = _vector(response, "response")
    n = len(y)
    if n < 2:
        raise ValueError("at least two observations are required")
    mean = np.asarray(baseline_mean, dtype=float)
    try:
        mean = np.broadcast_to(mean, y.shape)
    except ValueError as exc:
        raise ValueError("baseline_mean must be scalar or match response") from exc
    covariance = np.asarray(covariance_shape, dtype=float)
    if (
        not np.all(np.isfinite(mean))
        or covariance.shape != (n, n)
        or not np.all(np.isfinite(covariance))
        or not np.allclose(covariance, covariance.T, rtol=1e-12, atol=1e-14)
    ):
        raise ValueError("covariance_shape must be finite, symmetric, and n by n")
    a0, c0 = float(location_anchor), float(log_scale_anchor)
    if not math.isfinite(a0) or not math.isfinite(c0):
        raise ValueError("anchors must be finite")
    try:
        factor = linalg.cholesky(covariance, lower=True, check_finite=False)
    except linalg.LinAlgError as exc:
        raise ValueError("covariance_shape must be positive definite") from exc
    design = linalg.solve_triangular(
        factor, np.ones(n), lower=True, check_finite=False
    )
    white_y = linalg.solve_triangular(
        factor, y - mean, lower=True, check_finite=False
    )
    information = float(design @ design)
    location_hat = float(design @ white_y / information)
    white_residual = white_y - location_hat * design
    residual_quadratic = float(white_residual @ white_residual)
    if not residual_quadratic > 0:
        raise ValueError("positive residual variation is required for these pivots")
    df = n - 1
    level_numerator = (location_hat - a0) * math.sqrt(information)
    level_student = level_numerator * math.sqrt(df / residual_quadratic)
    level_z = student_normal_score(level_student, df)
    scale_z = chi_square_normal_score(
        math.log(residual_quadratic) - 2.0 * c0, df, log_value=True
    )
    joint_level = level_numerator * math.exp(-c0)
    joint_z = np.asarray([joint_level, scale_z], dtype=float)
    if not np.all(np.isfinite(joint_z)):
        raise FloatingPointError("the joint pivot exceeds floating-point range")
    radius = math.hypot(joint_level, scale_z)
    return GaussianGLSPivots(
        n=n, df=df, information=information, location_hat=location_hat,
        residual_quadratic=residual_quadratic, level_student=level_student,
        level_z=level_z, scale_z=scale_z, joint_z=joint_z,
        joint_log_pvalue=-0.5 * radius * radius,
        location_anchor=a0, log_scale_anchor=c0,
    )


def joint_radius_pvalues(evidence: ArrayLike, *, log: bool = False) -> FloatArray:
    """Exact chi-square(2) radius p-values, with a log option for tiny tails."""
    evidence = np.asarray(evidence, dtype=float)
    if (
        evidence.ndim != 2 or evidence.shape[1] != 2
        or not np.all(np.isfinite(evidence))
    ):
        raise ValueError("joint evidence must have shape (patients, 2)")
    radii = np.hypot(evidence[:, 0], evidence[:, 1])
    log_values = -0.5 * radii * radii
    # Very small ordinary p-values may underflow; the log result is retained.
    return log_values if log else np.exp(log_values)


def _broadcast_patient(value: ArrayLike, m: int, name: str) -> FloatArray:
    try:
        result = np.broadcast_to(np.asarray(value, dtype=float), (m,)).copy()
    except ValueError as exc:
        raise ValueError(f"{name} must be scalar or have one value per patient") from exc
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be finite")
    return result


@dataclass(frozen=True)
class SignatureEstimate:
    """Effects in physical units: unshrunken estimates and the reported signature.

    ``unshrunken`` holds, for every patient, the departures of the unshrunken
    estimates from the anchors: the GLS level estimate minus its anchor and the
    median-unbiased log-scale estimate minus its anchor. ``departures`` is the
    reported signature: the unshrunken departures multiplied by the ratio of
    the fitted to the observed group radius. It is nonzero exactly for the
    selected patients. ``location`` and ``log_scale`` are the anchors plus the
    reported signature.
    """

    location: FloatArray
    log_scale: FloatArray
    departures: FloatArray
    unshrunken: FloatArray
    selected: NDArray[np.bool_]


def unshrunken_effects(
    location_hat: ArrayLike,
    residual_quadratic: ArrayLike,
    df: ArrayLike,
    *,
    location_anchor: ArrayLike = 0.0,
    log_scale_anchor: ArrayLike = 0.0,
) -> FloatArray:
    """Departures of the unshrunken effect estimates from the anchors.

    One row per patient: the GLS level estimate minus its anchor, and
    0.5 * log(U / median) with U = exp(-2 * c0) * Q and the median of the
    chi-square law with ``df`` degrees of freedom. The second is the
    median-unbiased estimate of the log standard-deviation effect minus its
    anchor; it is not the Gaussian likelihood estimate.
    """
    location_hat = np.atleast_1d(np.asarray(location_hat, dtype=float))
    m = len(location_hat)
    if location_hat.ndim != 1 or not np.all(np.isfinite(location_hat)):
        raise ValueError("location_hat must be finite, one value per patient")
    quadratic = _broadcast_patient(residual_quadratic, m, "residual_quadratic")
    df = _broadcast_patient(df, m, "df")
    a0 = _broadcast_patient(location_anchor, m, "location_anchor")
    c0 = _broadcast_patient(log_scale_anchor, m, "log_scale_anchor")
    if np.any(quadratic <= 0) or np.any(df <= 0):
        raise ValueError("residual_quadratic and degrees of freedom must be positive")
    log_median = np.asarray(
        [chi_square_log_quantile_from_normal(0.0, value) for value in df]
    )
    effects = np.column_stack(
        [location_hat - a0, 0.5 * (np.log(quadratic) - 2.0 * c0 - log_median)]
    )
    if not np.all(np.isfinite(effects)):
        raise FloatingPointError("the unshrunken effects exceed numerical range")
    return effects


def radial_signature(
    evidence: ArrayLike,
    coefficients: ArrayLike,
    unshrunken: ArrayLike,
    *,
    location_anchor: ArrayLike = 0.0,
    log_scale_anchor: ArrayLike = 0.0,
) -> SignatureEstimate:
    """Report effects by radial shrinkage of the unshrunken estimates.

    ``evidence`` holds the pairs given to group SLOPE, analytic or calibrated,
    and ``coefficients`` its fitted pairs, (d_i / S_i) Z_i with S_i the radius
    of the pair and d_i the scalar SLOPE solution for the radii. The reported
    signature of patient i is (d_i / S_i) times its unshrunken departures, in
    physical units; a patient that is not selected has d_i = 0. This operation
    gives no selective confidence interval.
    """
    evidence = np.asarray(evidence, dtype=float)
    coefficients = np.asarray(coefficients, dtype=float)
    unshrunken = np.asarray(unshrunken, dtype=float)
    for name, value in (
        ("evidence", evidence), ("coefficients", coefficients),
        ("unshrunken", unshrunken),
    ):
        if value.ndim != 2 or value.shape[1] != 2 or not np.all(np.isfinite(value)):
            raise ValueError(f"{name} must be a finite matrix with two columns")
    m = len(evidence)
    if len(coefficients) != m or len(unshrunken) != m:
        raise ValueError("evidence, coefficients and unshrunken must have one row per patient")
    a0 = _broadcast_patient(location_anchor, m, "location_anchor")
    c0 = _broadcast_patient(log_scale_anchor, m, "log_scale_anchor")
    radius = np.hypot(evidence[:, 0], evidence[:, 1])
    fitted = np.hypot(coefficients[:, 0], coefficients[:, 1])
    if np.any(fitted > radius * (1.0 + 1e-12)):
        raise ValueError("a fitted radius exceeds the radius of its pair")
    factor = np.divide(fitted, radius, out=np.zeros(m), where=radius > 0)
    departures = factor[:, None] * unshrunken
    selected = fitted > 0
    return SignatureEstimate(
        location=a0 + departures[:, 0], log_scale=c0 + departures[:, 1],
        departures=departures, unshrunken=unshrunken, selected=selected,
    )


@dataclass(frozen=True)
class JointSLOPEFit:
    """Joint patient evidence, fitted pairs, and effects in physical units."""

    evidence: FloatArray
    penalties: FloatArray
    coefficients: FloatArray
    log_pvalues: FloatArray
    signature: SignatureEstimate


def joint_slope_from_pivots(
    pivots: Sequence[GaussianGLSPivots], q: float
) -> JointSLOPEFit:
    """Fit joint patient SLOPE to individually computed GLS pivots."""
    if not pivots:
        raise ValueError("at least one patient is required")
    evidence = np.vstack([pivot.joint_z for pivot in pivots])
    penalties = joint_bh_penalties(len(pivots), q)
    coefficients = group_slope(evidence, penalties)
    anchors = dict(
        location_anchor=[pivot.location_anchor for pivot in pivots],
        log_scale_anchor=[pivot.log_scale_anchor for pivot in pivots],
    )
    unshrunken = unshrunken_effects(
        [pivot.location_hat for pivot in pivots],
        [pivot.residual_quadratic for pivot in pivots],
        [pivot.df for pivot in pivots],
        **anchors,
    )
    signature = radial_signature(evidence, coefficients, unshrunken, **anchors)
    return JointSLOPEFit(
        evidence=evidence, penalties=penalties, coefficients=coefficients,
        log_pvalues=joint_radius_pvalues(evidence, log=True),
        signature=signature,
    )
