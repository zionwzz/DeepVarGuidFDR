"""Deterministic mathematical/implementation checks; no Monte Carlo study."""

import itertools
import math
import unittest

import numpy as np
from scipy import linalg, special, stats

from simulations.calibrated_slope import (
    chi_square_log_quantile_from_normal,
    chi_square_normal_score,
    decreasing_isotonic,
    gaussian_gls_pivots,
    group_slope,
    joint_bh_penalties,
    joint_radius_pvalues,
    joint_slope_from_pivots,
    normal_bh_penalties,
    radial_signature,
    slope_prox,
    slope_support_size,
    student_normal_score,
    unshrunken_effects,
)


class CalibratedSLOPEChecks(unittest.TestCase):
    def test_bh_and_slope_are_different(self):
        penalties = normal_bh_penalties(2, 0.05)
        observed = penalties + np.array([-0.10, 0.05])
        pvalues = 2 * stats.norm.sf(observed)
        admissible = np.flatnonzero(
            np.sort(pvalues) <= 0.05 * np.arange(1, 3) / 2
        )
        self.assertEqual(int(admissible[-1] + 1), 2)
        np.testing.assert_array_equal(slope_prox(observed, penalties), [0, 0])

    def test_pava_and_first_maximizer_including_ties(self):
        np.testing.assert_allclose(
            decreasing_isotonic([3, 1, 2, 0]), [3, 1.5, 1.5, 0]
        )
        np.testing.assert_array_equal(
            decreasing_isotonic([-0.10, 0.05], nonnegative=True), [0, 0]
        )
        for values in itertools.product(range(4), repeat=3):
            values = np.array(values, dtype=float) * [1, -1, 1]
            for penalties in ([3, 2, 1], [2.5, 1.5, 0.5]):
                fitted = slope_prox(values, penalties)
                expected = slope_support_size(values, penalties)
                self.assertEqual(int(np.count_nonzero(fitted)), expected)
                for selected in np.flatnonzero(fitted):
                    reduced = slope_prox(
                        np.delete(values, selected), np.asarray(penalties)[1:]
                    )
                    self.assertEqual(np.count_nonzero(reduced), expected - 1)

    def test_group_radial_reduction_and_rotation(self):
        evidence = np.array([[4., 3.], [-2., 0.], [0., 0.], [1., -3.]])
        penalties = joint_bh_penalties(len(evidence), 0.1)
        fitted = group_slope(evidence, penalties)
        radii = np.linalg.norm(evidence, axis=1)
        np.testing.assert_allclose(
            np.linalg.norm(fitted, axis=1),
            slope_prox(radii, penalties), atol=2e-15,
        )
        rotation = np.array([[0.6, -0.8], [0.8, 0.6]])
        np.testing.assert_allclose(
            group_slope(evidence @ rotation, penalties), fitted @ rotation,
            atol=2e-15,
        )
        self.assertEqual(
            np.count_nonzero(np.linalg.norm(fitted, axis=1)),
            slope_support_size(radii, penalties),
        )

    @staticmethod
    def _constructed_patient(level, residual_radius):
        n = 6
        rho = 0.6
        distances = np.abs(np.arange(n)[:, None] - np.arange(n)[None, :])
        multipliers = np.array([0.7, 1.2, 1.4, 0.9, 1.1, 1.6])
        shape = multipliers[:, None] * rho**distances * multipliers[None, :]
        baseline = np.linspace(-0.4, 0.7, n)
        a0, c0 = 0.8, -0.25
        factor = linalg.cholesky(shape, lower=True)
        white_one = linalg.solve_triangular(factor, np.ones(n), lower=True)
        information = white_one @ white_one
        direction = white_one / np.sqrt(information)
        residual_direction = np.eye(n)[-1] - direction[-1] * direction
        residual_direction /= np.linalg.norm(residual_direction)
        whitened = (
            a0 * white_one
            + np.exp(c0) * (level * direction + residual_radius * residual_direction)
        )
        y = baseline + factor @ whitened
        pivots = gaussian_gls_pivots(
            y, baseline, shape,
            location_anchor=a0, log_scale_anchor=c0,
        )
        return pivots, information, a0, c0

    def test_gls_projection_components_and_serial_whitening(self):
        for level in (-3., 0., 2.):
            for residual_radius in (0.6, 1.7, 4.):
                pivot, information, a0, c0 = self._constructed_patient(
                    level, residual_radius
                )
                self.assertAlmostEqual(pivot.information, information, places=12)
                self.assertAlmostEqual(
                    pivot.location_hat,
                    a0 + np.exp(c0) * level / np.sqrt(information), places=12,
                )
                self.assertAlmostEqual(
                    pivot.residual_quadratic,
                    np.exp(2*c0) * residual_radius**2, places=12,
                )
                self.assertAlmostEqual(
                    pivot.level_student,
                    level * np.sqrt(pivot.df) / residual_radius, places=11,
                )
                self.assertAlmostEqual(pivot.joint_z[0], level, places=12)
                expected_scale = stats.norm.ppf(
                    stats.chi2.cdf(residual_radius**2, pivot.df)
                )
                self.assertAlmostEqual(pivot.scale_z, expected_scale, places=11)
                self.assertAlmostEqual(
                    pivot.joint_log_pvalue,
                    -0.5 * (level**2 + expected_scale**2), places=11,
                )

    def test_chi_square_tail_transform_and_inverse(self):
        for df in (1., 7., 50.):
            for z in (-50., -12., -2., 0., 2., 12., 50.):
                log_quantile = chi_square_log_quantile_from_normal(z, df)
                recovered = chi_square_normal_score(
                    log_quantile, df, log_value=True
                )
                self.assertTrue(math.isfinite(log_quantile))
                self.assertAlmostEqual(recovered, z, delta=2e-9)
        # Lower CDF and upper survival both underflow in ordinary probability.
        low = chi_square_normal_score(-2000., 7., log_value=True)
        high = chi_square_normal_score(100., 7., log_value=True)
        self.assertTrue(math.isfinite(low) and low < -50)
        self.assertTrue(math.isfinite(high) and high > 1e10)

    def test_student_tails_and_scalar_df(self):
        for df in (2., 7., 100.):
            for value in (0., 2., 1e10, 1e100):
                positive = student_normal_score(value, df)
                negative = student_normal_score(-value, df)
                self.assertTrue(math.isfinite(positive))
                self.assertEqual(positive, -negative)
                expected_log_tail = float(stats.t.logsf(value, df))
                if math.isfinite(expected_log_tail):
                    self.assertAlmostEqual(
                        float(special.log_ndtr(-positive)), expected_log_tail,
                        delta=2e-10 * max(1, abs(expected_log_tail)),
                    )

    def test_underflow_fallbacks_against_closed_form_distributions(self):
        # Chi-square(2) is exponential with mean two: these comparisons do
        # not reuse the incomplete-gamma implementation to define the target.
        self.assertAlmostEqual(
            chi_square_normal_score(10000., 2.),
            float(-special.ndtri_exp(-5000.)), places=11,
        )
        self.assertAlmostEqual(
            chi_square_normal_score(-2000., 2., log_value=True),
            float(special.ndtri_exp(-2000. - math.log(2.))), places=11,
        )
        self.assertAlmostEqual(
            chi_square_log_quantile_from_normal(-50., 2.),
            math.log(2.) + float(special.log_ndtr(-50.)), places=9,
        )
        # For t_2, survival is 1/[sqrt(t^2+2){sqrt(t^2+2)+t}].
        # At 1e200 its log equals -log(2)-2log(t) to floating precision.
        expected_log_tail = -math.log(2.) - 2 * math.log(1e200)
        self.assertAlmostEqual(
            student_normal_score(1e200, 2.),
            float(-special.ndtri_exp(expected_log_tail)), places=11,
        )

    def test_radial_shrinkage_of_the_unshrunken_estimates(self):
        pivots = [
            self._constructed_patient(level, radius)[0]
            for level, radius in ((0.1, 2.2), (0.3, 2.0), (6., 1.7), (-7., 4.))
        ]
        _, _, a0, c0 = self._constructed_patient(0., 1.)
        evidence = np.vstack([pivot.joint_z for pivot in pivots])
        coefficients = group_slope(evidence, joint_bh_penalties(len(pivots), 0.1))
        unshrunken = unshrunken_effects(
            [pivot.location_hat for pivot in pivots],
            [pivot.residual_quadratic for pivot in pivots],
            [pivot.df for pivot in pivots],
            location_anchor=a0, log_scale_anchor=c0,
        )
        # the unshrunken estimates: GLS level and median-unbiased log scale
        for row, pivot in zip(unshrunken, pivots):
            self.assertAlmostEqual(row[0], pivot.location_hat - a0, places=12)
            self.assertAlmostEqual(
                row[1],
                0.5 * math.log(
                    pivot.residual_quadratic / stats.chi2.ppf(0.5, pivot.df)
                ) - c0, places=12,
            )
        self.assertTrue(np.all(unshrunken != 0))
        signature = radial_signature(
            evidence, coefficients, unshrunken,
            location_anchor=a0, log_scale_anchor=c0,
        )
        selected = np.any(coefficients != 0, axis=1)
        np.testing.assert_array_equal(selected, [False, False, True, True])
        np.testing.assert_array_equal(signature.selected, selected)
        # the reported signature is nonzero exactly for the selected patients
        np.testing.assert_array_equal(
            np.any(signature.departures != 0, axis=1), selected
        )
        np.testing.assert_array_equal(signature.departures[~selected], 0.)
        # a selected patient: unshrunken estimates times fitted over observed radius
        radius = np.linalg.norm(evidence, axis=1)
        factor = np.linalg.norm(coefficients, axis=1) / radius
        self.assertTrue(np.all((factor[selected] > 0) & (factor[selected] < 1)))
        np.testing.assert_allclose(
            signature.departures, factor[:, None] * unshrunken, atol=1e-15
        )
        np.testing.assert_allclose(signature.location, a0 + signature.departures[:, 0])
        np.testing.assert_allclose(signature.log_scale, c0 + signature.departures[:, 1])
        # the unshrunken estimates are returned for every patient
        np.testing.assert_array_equal(signature.unshrunken, unshrunken)
        # without shrinkage the report is the unshrunken estimate
        whole = radial_signature(evidence, evidence, unshrunken)
        np.testing.assert_allclose(whole.departures, unshrunken, atol=1e-15)
        # extreme log scales stay finite
        extreme = unshrunken_effects([0., 0.], [1e-300, 1e300], [1., 50.])
        self.assertTrue(np.all(np.isfinite(extreme)))

    def test_joint_fit_and_log_pvalues(self):
        pivots = [
            self._constructed_patient(level, 1.7)[0]
            for level in (0., 0.2, 6., -7.)
        ]
        fitted = joint_slope_from_pivots(pivots, q=0.1)
        np.testing.assert_array_equal(
            fitted.signature.selected,
            np.any(fitted.coefficients != 0, axis=1),
        )
        np.testing.assert_array_equal(
            np.any(fitted.signature.departures != 0, axis=1),
            fitted.signature.selected,
        )
        np.testing.assert_allclose(
            fitted.signature.unshrunken[:, 0],
            [pivot.location_hat - pivot.location_anchor for pivot in pivots],
        )
        np.testing.assert_allclose(
            fitted.log_pvalues,
            [pivot.joint_log_pvalue for pivot in pivots],
        )
        np.testing.assert_allclose(
            joint_radius_pvalues([[3., 4.]]), [math.exp(-12.5)]
        )
        np.testing.assert_array_equal(
            joint_radius_pvalues([[100., 0.]], log=True), [-5000.]
        )

    def test_invalid_inputs_are_explicit(self):
        with self.assertRaises(ValueError):
            slope_prox([1., 2.], [1., 2.])
        with self.assertRaises(ValueError):
            gaussian_gls_pivots([1., 2.], 0., [[1., 2.], [2., 1.]])
        with self.assertRaises(ValueError):
            chi_square_normal_score(1., 0.)
        with self.assertRaises(ValueError):
            normal_bh_penalties(2, 1.)
        with self.assertRaises(ValueError):
            radial_signature([[1., 0.]], [[2., 0.]], [[1., 1.]])
        with self.assertRaises(ValueError):
            unshrunken_effects([0.], [0.], [3.])


if __name__ == "__main__":
    unittest.main()
