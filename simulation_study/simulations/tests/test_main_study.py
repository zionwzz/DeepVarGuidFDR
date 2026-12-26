import json
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from simulations import simulation_base as sb, main_designs as md, main_study as runner
from simulations import second_stage as rs
from simulations.calibrated_slope import group_slope, joint_bh_penalties

RES = Path(runner.ROOT) / "simulations/results/main_study"
TABLE = Path(rs.HERE) / "results/reference_tables/pivot_n304_r0_d4000_s0.npy"
NEEDS_TABLE = unittest.skipUnless(TABLE.exists(), "the reference functions are not unpacked here")


def small(**changes):
    """A design small enough for a unit test, with a reference set of 304 patients, a size whose function is stored."""
    return md.Design("TEST_small", "R", **{"m": 200, "N": 104, "lengths": (60, 80), **changes})


class DesignTests(unittest.TestCase):
    def test_cell_counts_and_identifiers(self):
        counts = {e: len(runner.cells(e)) for e in runner.EXPERIMENTS}
        self.assertEqual(counts, {"R": 15, "G": 24, "S": 9, "K": 13, "N": 15, "H": 25})
        ids = [d.cell_id for e in runner.EXPERIMENTS for d in runner.cells(e)]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(sum(d.reps for e in runner.EXPERIMENTS for d in runner.cells(e)), 43900)

    def test_only_the_strength_experiment_varies_the_strength(self):
        for e in md.EXPERIMENTS:
            strengths = {d.r for d in md.cells(e)}
            self.assertEqual(strengths, set(md.STRENGTHS) if e == "G" else {2.0})

    def test_all_null_cells_have_no_nonnull_patient_in_either_cohort(self):
        null = [d for d in md.cells("R") if "all_null" in d.cell_id]
        self.assertEqual(len(null), 2)
        for d in null:
            self.assertEqual((d.pi0, d.cal_fraction, d.reps), (1.0, 0.0, 2000))

    def test_neural_cells_advance_together(self):
        tasks = md.task_list(["N"])
        first_block = [d.cell_id for _, d, start, _ in tasks[:15]]
        self.assertEqual(sorted(first_block), sorted(d.cell_id for d in md.cells("N")))
        self.assertTrue(all(start == 0 for _, _, start, _ in tasks[:15]))

    def test_recorded_manifests_are_those_of_the_designs(self):
        for experiment in runner.EXPERIMENTS:
            path = RES / experiment / "manifest.json"
            if not path.exists():
                self.skipTest("the records of the main study are not unpacked here")
            recorded = json.loads(path.read_text())
            current = json.loads(json.dumps(runner.manifest(experiment)))
            for key in current:
                if key not in ("python", "packages"):
                    self.assertEqual(recorded[key], current[key], (experiment, key))


class CohortTests(unittest.TestCase):
    def test_one_sided_contamination_changes_signs_and_nothing_else(self):
        d = small(innovation="t5", cal_fraction=0.3, cal_direction="both", cal_positive=0.9, N=3000)
        balanced = replace(d, cal_positive=0.5)
        cell = md.base_cell(d)
        one = md.calibration_cohort(cell, d, md.stream(d, 0, "data"))
        two = md.calibration_cohort(cell, balanced, md.stream(d, 0, "data"))
        signs_a, signs_c = [], []
        for g, h in zip(one["groups"], two["groups"]):
            np.testing.assert_allclose(np.abs(g["a"]), np.abs(h["a"]))
            np.testing.assert_allclose(np.abs(g["c"]), np.abs(h["c"]))
            noise = lambda x: (x["y"] - x["a"][:, None]) / np.exp(x["c"][:, None])
            np.testing.assert_allclose(noise(g), noise(h), atol=1e-10)
            signs_a.extend(np.sign(g["a"][g["nonnull"]]))
            signs_c.extend(np.sign(g["c"][g["nonnull"]]))
        self.assertAlmostEqual(float(np.mean(one["nonnull"])), 0.3, delta=0.03)
        self.assertAlmostEqual(float(np.mean(np.array(signs_a) > 0)), 0.9, delta=0.04)
        self.assertAlmostEqual(float(np.mean(np.array(signs_c) > 0)), 0.9, delta=0.04)
        # the two signs are drawn independently
        both_up = float(np.mean((np.array(signs_a) > 0) & (np.array(signs_c) > 0)))
        self.assertAlmostEqual(both_up, 0.81, delta=0.05)

    @NEEDS_TABLE
    def test_benchmark_equals_analytic_calibration_under_the_correct_gaussian_model(self):
        rows = runner.known_replicate(small(), 0)
        pick = lambda arm: [(r["q"], r["method"], r["R"], r["V"]) for r in rows if r["calibration"] == arm]
        self.assertEqual(pick("oracle"), pick("analytic"))

    @NEEDS_TABLE
    def test_benchmark_ignores_the_working_errors(self):
        # an ignored correlation and a patient-specific mean error change every arm except the benchmark
        d = small(working_rho="zero", patient_bias_sd=1.0)
        rows = runner.known_replicate(d, 1)
        cell, rng = md.base_cell(d), md.stream(d, 1, "data")
        scr = sb.cohort(cell, rng, d.m, d.pi0)
        exact = np.empty((d.m, 2))
        for g in scr["groups"]:
            v = sb._prewhiten(g["y"], d.rho)
            exact[g["idx"]] = md._pair(v, sb._prewhiten(np.ones_like(g["y"]), d.rho))
        selected = np.linalg.norm(group_slope(exact, joint_bh_penalties(d.m, 0.05)), axis=1) > 0
        recorded = [r for r in rows if r["calibration"] == "oracle" and r["method"] == "GS" and r["q"] == 0.05][0]
        self.assertEqual(int(selected.sum()), int(recorded["R"]))

    @NEEDS_TABLE
    def test_a_repetition_is_reproducible_and_has_every_arm(self):
        d = small(innovation="t5")
        first, second = runner.known_replicate(d, 2), runner.known_replicate(d, 2)
        self.assertEqual(first, second)
        arms = {r["calibration"] for r in first}
        self.assertEqual(arms, {"analytic", "NS", "NS2", "TS", "TSq", "TS8", "PL", "TS0", "PL0", "oracle"})
        self.assertEqual(len(first), 10 * 2 * 2)
        for r in first:
            self.assertTrue(0.0 <= r["FDP"] <= 1.0)


if __name__ == "__main__":
    unittest.main()
