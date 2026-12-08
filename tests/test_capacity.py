"""Capacity definitions, legacy runner routing, and small original-rule trials."""

from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch

import jax
import numpy as np

from lib import driver, utils


REPO_ROOT = Path(__file__).resolve().parents[1]


class CapacityTests(unittest.TestCase):
    def test_snr_uses_mean_difference_and_pooled_population_variance(self):
        familiar = np.array([[[4, 6], [2, 6]], [[2, 4], [1, 3]]], dtype=np.float32)
        steady = np.array([[[0, 2], [0, 4]], [[2, 4], [4, 8]]], dtype=np.float32)
        # Steady moments: means [2, 4], variances [2, 8].
        expected = np.array([[3 / np.sqrt(3), 0], [1 / np.sqrt(3), -2 / 3]])
        result = utils.snr_curve(familiar, steady)
        np.testing.assert_allclose(result, expected, rtol=1e-14)
        self.assertEqual(result.dtype, np.float64)
        # Translation and positive scaling cannot change discriminability.
        np.testing.assert_allclose(utils.snr_curve(3 * familiar + 10, 3 * steady + 10), result)

    def test_zero_variance_has_explicit_separation_semantics(self):
        familiar = np.array([[[3, 3]], [[2, 2]], [[1, 1]]])
        steady = np.full((2, 1, 3), 2)
        snr = utils.snr_curve(familiar, steady)
        np.testing.assert_array_equal(snr[:, 0], [np.inf, 0, -np.inf])
        np.testing.assert_array_equal(utils.capacity_from_snr(snr), [0])

    def test_crossings_include_equality_and_average_previous_ages(self):
        snr = np.array([
            [2, 2, 0, 2], [1, 2, 0, 0], [0, 2, 0, 2],
            [2, 2, 0, 0], [0, 2, 0, 0],
        ], dtype=float)
        # First column crosses after ages 1 and 3; last after ages 0 and 2.
        np.testing.assert_array_equal(utils.capacity_from_snr(snr), [2, 0, 0, 1])
        np.testing.assert_array_equal(utils.capacity_from_snr(snr, 1.5), [1.5, 0, 0, 1])
        np.testing.assert_array_equal(utils.capacity_from_snr(snr[:1]), np.zeros(4))
        np.testing.assert_array_equal(utils.capacity_from_snr(np.array([[0.], [2.]])), [0])

    def test_dispatch_preserves_legacy_results_and_snr_inputs(self):
        means = np.array([4., 4., 0., 4., 0.])
        familiar = (means[:, None, None] + np.array([-1., 1.]))
        steady = np.array([[[0., 2.]]])
        original = familiar.copy(), steady.copy()
        for upper in (None, np.array([2.5])):
            np.testing.assert_array_equal(
                utils.capacity(familiar, steady, upper),
                utils.capacity_numba(familiar, steady, upper),
            )
        np.testing.assert_array_equal(utils.capacity(familiar, steady, metric="snr"), [2])
        np.testing.assert_array_equal(familiar, original[0])
        np.testing.assert_array_equal(steady, original[1])
        with self.assertRaises(ValueError):
            utils.capacity(familiar, steady, metric="unknown")

    def test_rejects_invalid_records_and_thresholds(self):
        valid = np.ones((2, 1, 3))
        for invalid in (np.ones((2, 3)), np.ones((0, 1, 3)), valid * np.nan,
                        valid * np.inf, valid.astype(complex)):
            with self.subTest(shape=invalid.shape), self.assertRaises(ValueError):
                utils.snr_curve(invalid, valid)
        with self.assertRaises(ValueError):
            utils.snr_curve(valid, np.ones((2, 2, 3)))
        for threshold in (0, -1, np.nan, np.inf):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                utils.capacity_from_snr(np.ones((2, 1)), threshold)
        with self.assertRaises(ValueError):
            utils.capacity_from_snr(np.array([[np.nan]]))


class RunnerTests(unittest.TestCase):
    def test_metric_options_keep_schedule_and_isolate_outputs(self):
        params = np.tile([4, 6, 1.5, 0.1, 2, 0.4, 123], (2, 1))
        self.check_runner("run.py", "Driver1_bScan", params, Path(), 6000)

    def test_parallel_metric_options_keep_schedule_and_isolate_outputs(self):
        betas = np.linspace(0.1, 0.9, 9)
        params = np.tile([4, 6, 1.5, 0.1, 2, 123, *betas], (2, 1))
        self.check_runner("run_parallel_states.py", "Driver1_parallel_states", params,
                          Path("int_variable_n_min1"), 3000, betas)

    def check_runner(self, script, driver_name, params, rule_folder, phase1_steps, betas=None):
        """Exercise each metric through the real runner using synthetic responses."""
        class RecordingDriver:
            instances = []

            def __init__(self, **kwargs):
                self.calls = []
                self.hyperD = kwargs["hyperD"]
                self.instances.append(self)

            def re_init(self, **kwargs):
                pass

            def run(self, **kwargs):
                self.calls.append(kwargs)
                n_scans = len(self.hyperD.b) if kwargs["bs"] is None else len(kwargs["bs"])
                means = np.array([4., 4., 0., 4., 0.])
                self.transient_record = np.broadcast_to(
                    means[:, None, None] + np.array([-1., 1.]), (5, n_scans, 2),
                ).copy()
                self.steady_record = np.broadcast_to(np.array([0., 2.]), (1, n_scans, 2)).copy()

        # Two rows preserve the runner's existing parameter-table convention.
        previous_cwd = Path.cwd()
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder) / "b_bk_grid_search"
            work.mkdir()
            try:
                os.chdir(work)
                cases = [([], Path(), 2.0),
                         (["--capacity-metric", "snr"], Path("capacity_snr/threshold_1.0"), 2.0),
                         (["--capacity-metric", "snr", "--snr-threshold", "2.576"],
                          Path("capacity_snr/threshold_2.576"), 0.0)]
                for options, metric_folder, expected in cases:
                    with patch.object(driver, driver_name, RecordingDriver), \
                            patch.object(np, "genfromtxt", return_value=params), \
                            patch("sys.argv", [script, *options]), \
                            redirect_stdout(io.StringIO()):
                        runpy.run_path(str(REPO_ROOT / "b_bk_grid_search" / script), run_name="__main__")
                    relative_path = metric_folder / rule_folder / "nd4_ns6/n2.csv"
                    saved = np.loadtxt(Path(folder) / "tmp_data" / relative_path, delimiter=",")
                    self.assertEqual(saved.shape, (18, 9))
                    np.testing.assert_array_equal(saved[:, 3:], expected)
                    if betas is not None:
                        np.testing.assert_allclose(saved[:, 2], np.tile(betas, 2))
                    calls = RecordingDriver.instances[-1].calls
                    self.assertEqual(len(calls), 12)
                    for call in calls:
                        self.assertEqual({k: v for k, v in call.items() if k != "bs"}, dict(
                            n_init_steps=10000, n_steps_phase1=phase1_steps, n_steps_phase2=20000,
                            n_steps_phase3=10000, test_every_phase3=50,
                        ))
                        if betas is not None:
                            self.assertIsNone(call["bs"])
            finally:
                os.chdir(previous_cwd)


class NotebookTests(unittest.TestCase):
    def test_notebook_executes_for_all_original_rules_and_both_input_types(self):
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib import pyplot as plt

        notebook = json.loads((REPO_ROOT / "test_capacity.ipynb").read_text())
        cells = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
        for rule in ("int", "nonint", "variable_target"):
            for coeff in (None, 2):
                with self.subTest(rule=rule, coeff=coeff), redirect_stdout(io.StringIO()):
                    namespace = {}
                    exec(cells[0], namespace)
                    namespace.update(
                        rule=rule, coeff=coeff, nd=4, ns=6, n=2, b=0.1, bk=1.5, beta=0.4,
                        n_init_steps=8, n_tested_patterns=4, n_steps_phase1=12,
                        n_steps_phase2=8, n_steps_phase3=8, resample_every=4,
                        test_every_phase3=2,
                    )
                    for source in cells[1:]:
                        exec(source, namespace)
                    self.assertEqual(namespace["responses"].shape, (8, 4))
                    self.assertEqual(namespace["steady_responses"].shape, (4, 4))
                    familiar = namespace["responses"].astype(float)
                    steady = namespace["steady_responses"].astype(float)
                    reference = (familiar.mean(axis=1) - steady.mean()) / np.sqrt(
                        familiar.var(axis=1) + steady.var(),
                    )
                    np.testing.assert_allclose(namespace["snr"], reference)
                    weights = np.asarray(namespace["my_driver"].state.w).copy()
                    namespace.update(snr_threshold=2., capacity_metric="quantile")
                    exec(cells[3], namespace)
                    np.testing.assert_array_equal(namespace["my_driver"].state.w, weights)
                    self.assertEqual(namespace["capacity"], namespace["quantile_capacity"])
                    plt.close("all")
        jax.clear_caches()


if __name__ == "__main__":
    unittest.main()
