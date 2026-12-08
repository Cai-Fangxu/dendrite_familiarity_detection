"""Fixed-noise runner routing and SNR on small noisy-recall simulations."""

from contextlib import redirect_stderr, redirect_stdout
import io
import os
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from lib import driver, input_gen, neurons, utils


SCRIPT = Path(__file__).resolve().parents[1] / "b_bk_grid_search_noisy" / "run.py"


class NoisyRunnerTests(unittest.TestCase):
    def test_fixed_conditions_metrics_resets_and_geometry_changes(self):
        for noise_type, driver_name, coeff_options, coeff_label in (
            ("synaptic", "Driver1_NoisyRecall_SynapseNoise", [], "infty"),
            ("dendritic", "Driver1_NoisyRecall_DendriteNoise", ["--coeff", "4"], "4.0"),
        ):
            for metric, threshold, expected in (("quantile", "1", 2.), ("snr", "1", 2.),
                                                ("snr", "2.576", 0.)):
                with self.subTest(noise_type=noise_type, metric=metric, threshold=threshold):
                    instances = []

                    class RecordingDriver:
                        def __init__(self, **kwargs):
                            self.settings = kwargs
                            self.calls = []
                            self.resets = []
                            instances.append(self)

                        def re_init(self, **kwargs):
                            self.resets.append(kwargs)

                        def run(self, **kwargs):
                            self.calls.append(kwargs)
                            means = np.array([4., 4., 0., 4., 0.])
                            self.transient_record = np.broadcast_to(
                                means[:, None, None] + np.array([-1., 1.]), (5, 13, 2),
                            ).copy()
                            self.steady_record = np.broadcast_to([0., 2.], (1, 13, 2)).copy()
                            self.upper99_s = np.full(13, 2.00001)

                    original_cwd = Path.cwd()
                    with tempfile.TemporaryDirectory() as folder:
                        work = Path(folder) / "b_bk_grid_search_noisy"
                        work.mkdir()
                        data = Path(folder) / "tmp_data"
                        data.mkdir()
                        params = np.array([[4, 6, 1.5, 0.1, 2, 0.4, 123],
                                           [4, 6, 1.6, 0.2, 2, 0.5, 124],
                                           [4, 8, 1.5, 0.1, 2, 0.4, 125]])
                        np.savetxt(data / "params_list_tmp.csv", params, delimiter=",")
                        try:
                            os.chdir(work)
                            options = ["--noise-type", noise_type, "--noise-level", "0.2",
                                       "--capacity-metric", metric, "--snr-threshold", threshold,
                                       *coeff_options]
                            with patch.object(driver, driver_name, RecordingDriver), \
                                    patch("sys.argv", [str(SCRIPT), *options]), \
                                    redirect_stdout(io.StringIO()):
                                runpy.run_path(str(SCRIPT), run_name="__main__")
                            root = data
                            if metric == "snr":
                                root = root / "capacity_snr" / f"threshold_{float(threshold)!r}"
                            root = root / "noisy" / noise_type / "noise_0.2" / f"coeff_{coeff_label}"
                            for ns, rows in ((6, 26), (8, 13)):
                                saved = np.loadtxt(root / f"nd4_ns{ns}" / "n2.csv", delimiter=",")
                                self.assertEqual(saved.shape, (rows, 9))
                                np.testing.assert_array_equal(saved[:, 3:], expected)
                            self.assertEqual(len(instances), 2)
                            self.assertEqual([len(obj.calls) for obj in instances], [12, 6])
                            self.assertEqual([len(obj.resets) for obj in instances], [1, 0])
                            self.assertIsNone(instances[0].resets[0]["initial_state"])
                            for obj, ns in zip(instances, (6, 8)):
                                self.assertEqual(obj.settings["noise_level"], 0.2)
                                self.assertEqual(obj.settings["neuron"].hyper.ns, ns)
                                generator_class = (input_gen.Normal if not coeff_options else
                                                   input_gen.Normal_Corr_across_Dendrites)
                                self.assertIsInstance(obj.settings["xs_generator"], generator_class)
                                for call in obj.calls:
                                    self.assertEqual({k: v for k, v in call.items() if k != "bs"}, dict(
                                        n_init_steps=10000, n_steps_phase1=3000, n_steps_phase2=20000,
                                        n_steps_phase3=10000, test_every_phase3=50,
                                    ))
                        finally:
                            os.chdir(original_cwd)

    def test_invalid_conditions_fail_before_loading_parameters(self):
        for options in (["--noise-type", "soma"], ["--noise-level", "-1"],
                        ["--noise-level", "nan"], ["--coeff", "0.5"],
                        ["--coeff", "inf"], ["--snr-threshold", "0"]):
            with self.subTest(options=options), patch("sys.argv", [str(SCRIPT), *options]), \
                    patch.object(np, "genfromtxt") as read_params, redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    runpy.run_path(str(SCRIPT), run_name="__main__")
                self.assertEqual(error.exception.code, 2)
                read_params.assert_not_called()


class NoisyRecordingTests(unittest.TestCase):
    def test_noisy_records_support_snr_without_changing_learning(self):
        hyper = neurons.HyperConfig1(nd=4, ns=6, n=2, b=0.1, bk=1.5, beta=0.4)
        dynamic = neurons.HyperDynConfig1(b=0.1, bk=1.5, beta=0.4)
        neuron = neurons.Neuron_Decay_Int(hyper)
        settings = dict(neuron=neuron, xs_generator=input_gen.Normal(4, 6),
                        rng=jax.random.PRNGKey(123), hyperD=dynamic,
                        resample_every=4, n_tested_patterns=4)
        phases = dict(n_init_steps=8, n_steps_phase1=12, n_steps_phase2=8,
                      n_steps_phase3=8, test_every_phase3=2, bs=jnp.array([0.1, 0.3]))
        clean = driver.Driver1_bScan(**settings)
        clean.run(**phases)
        for cls in (driver.Driver1_NoisyRecall_SynapseNoise, driver.Driver1_NoisyRecall_DendriteNoise):
            for level in (0., 0.2):
                with self.subTest(driver=cls.__name__, level=level):
                    noisy = cls(**settings, noise_level=level)
                    noisy.run(**phases)
                    np.testing.assert_allclose(noisy.state.w, clean.state.w, rtol=1e-6, atol=1e-6)
                    if level == 0:
                        np.testing.assert_allclose(noisy.transient_record, clean.transient_record, atol=1e-6)
                        np.testing.assert_allclose(noisy.steady_record, clean.steady_record, atol=1e-6)
                    else:
                        self.assertFalse(np.array_equal(noisy.transient_record, clean.transient_record))
                    familiar = noisy.transient_record.astype(float)
                    steady = noisy.steady_record.astype(float)
                    reference = (familiar.mean(axis=2) - steady.mean(axis=(0, 2))) / np.sqrt(
                        familiar.var(axis=2) + steady.var(axis=(0, 2)),
                    )
                    np.testing.assert_allclose(utils.snr_curve(familiar, steady), reference)
                    expected = []
                    for scan in reference.T:
                        crossings = np.flatnonzero((scan[:-1] >= 1) & (scan[1:] < 1))
                        expected.append(crossings.mean() if crossings.size else 0.)
                    np.testing.assert_array_equal(utils.capacity(familiar, steady, metric="snr"), expected)


if __name__ == "__main__":
    unittest.main()
