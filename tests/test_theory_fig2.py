"""Figure 2 protocol, Gaussian R7 integration, storage, and plotting checks."""

from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from theory_check.fig2.statistics import (
    estimate_rates, gaussian_factor, pair_overlaps, r7_samples, summarize_replicates,
)
from theory_check.common.runtime import stream_key
from theory_check.fig2.forks import fork_rates, measure_forks
from theory_check.fig2.run import fork_key, main, recording_schedule, resolve_config, select_pairs, train_replicate
from theory_check.common.spherical import Rule, amplitudes, indexed_key, initialize_weights, train_segment
from plot_scripts.theory_fig2.plot_overlaps import (
    comparison_panel, load_run, main as plot_main, stage_color_mapping, subsample_points,
)


class Figure2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_x64 = jax.config.jax_enable_x64
        jax.config.update("jax_enable_x64", True)

    @classmethod
    def tearDownClass(cls):
        jax.config.update("jax_enable_x64", cls.previous_x64)

    def config(self):
        return dict(nd=2, n=1, rules=[dict(name="nwta", b=0.5, kappa=0.5),
                                     dict(name="variable_target", b=0.5, kappa=0.5)],
                    seeds=[2, 7], training_steps=6, record_every=2,
                    stages=[0, 3, 6],
                    sampling=dict(theory_samples=32, theory_batch_size=11,
                                  forks=7, fork_steps=[1, 3], fork_batch_size=3))

    def test_configuration_and_random_or_explicit_pairs(self):
        config, rules = resolve_config(self.config())
        self.assertEqual(rules[0].ns, 30000)
        self.assertEqual(config["output_root"], "/media/fangxu/T7/dendritic_computation/theory_fig2")
        np.testing.assert_array_equal(select_pairs(config, 2), [[0, 1]])
        chosen = select_pairs(config, 100)
        np.testing.assert_array_equal(chosen, select_pairs(config, 100))
        self.assertEqual(len({tuple(pair) for pair in chosen}), 6)
        self.assertTrue(np.all(chosen[:, 0] < chosen[:, 1]))
        explicit, _ = resolve_config(dict(self.config(), pairs=[[1, 0]]))
        np.testing.assert_array_equal(select_pairs(explicit, 2), [[0, 1]])
        for update in (dict(pairs=[]), dict(pairs=[[0, 0]]), dict(pairs=[[0, 2]]),
                       dict(pairs=[[0, 1], [1, 0]]), dict(pairs=[[True, 0]]),
                       dict(condition="independent"), dict(seeds=[0]), dict(seeds=[0, 0]),
                       dict(stages=[7]), dict(stages=[-1]), dict(stages=[0, 0]), dict(record_every=False),
                       dict(window_starts=[0]), dict(sampling={"forks": 1}),
                       dict(sampling={"fork_steps": [0]}), dict(sampling={"fork_steps": [1, 1]}),
                       dict(sampling={"theory_samples": 1}), dict(unrecognized=True),
                       dict(rules=[dict(name="nwta_decay", b=1, kappa=1, beta_decay=1)])):
            with self.subTest(update=update), self.assertRaises(ValueError):
                resolve_config(dict(self.config(), **update))

    def test_schedule_records_start_states_without_extending_training_for_forks(self):
        config, _ = resolve_config(self.config())
        times, stages = recording_schedule(config)
        np.testing.assert_array_equal(times, [0, 2, 3, 4, 6])
        np.testing.assert_array_equal(stages, [0, 3, 6])
        default_path = Path(__file__).resolve().parents[1] / "theory_check/fig2/config.example.json"
        default, _ = resolve_config(json.loads(default_path.read_text()))
        times, stages = recording_schedule(default)
        self.assertEqual(times[-1], default["training_steps"])
        np.testing.assert_array_equal(stages, default["stages"])

    def test_factor_preserves_gram_even_when_singular(self):
        rng = np.random.default_rng(2)
        for nd, ns in ((3, 8), (8, 3), (4, 4)):
            w = rng.normal(size=(nd, ns))
            w[1] = w[0]
            factor = gaussian_factor(w)
            self.assertEqual(factor.shape, (nd, min(nd, ns)))
            np.testing.assert_allclose(factor @ factor.T, w @ w.T, atol=1e-13)

    def test_selected_integrand_matches_full_matrix_r7(self):
        rng = np.random.default_rng(3)
        w = rng.normal(size=(4, 3))
        w /= np.linalg.norm(w, axis=1, keepdims=True)
        q = w @ w.T
        u = rng.normal(size=(40, 3)) @ w.T
        pairs = np.array([[0, 1], [0, 3], [2, 3]])
        for name in ("threshold", "nwta", "variable_target", "softmax_int", "softmax_nonint"):
            rule = Rule(name, 4, 3, n=2, b=0.5, kappa=0.7, eta=1.2, beta_select=0.4)
            a = amplitudes(u, rule)
            c, f = a.T @ a / len(u), a.T @ u / len(u)
            radial = np.diag(f) + np.diag(c) / 2
            full = c + f + f.T - q * (radial[:, None] + radial[None, :])
            _, sampled = r7_samples(u, a, pair_overlaps(w, pairs), pairs)
            np.testing.assert_allclose(sampled.mean(axis=0), full[pairs[:, 0], pairs[:, 1]], atol=1e-14)

    def test_mc_matches_analytic_constant_amplitude_rate_and_batching(self):
        rng = np.random.default_rng(4)
        w = rng.normal(size=(3, 8))
        w /= np.linalg.norm(w, axis=1, keepdims=True)
        pairs = np.array([[0, 1], [0, 2]])
        rule = Rule("softmax_int", 3, 8, eta=1.5, beta_select=0)
        result = estimate_rates(w, rule, pairs, np.random.default_rng(5), 30000, 113)
        expected = (rule.eta / rule.nd)**2 * (1 - pair_overlaps(w, pairs))
        self.assertTrue(np.all(np.abs(result["rate"] - expected) < 5 * result["se"]))
        for size in (1, 13, 101):
            actual = estimate_rates(w, rule, pairs, np.random.default_rng(6), 101, size)
            u = np.random.default_rng(6).normal(size=(101, 3)) @ gaussian_factor(w).T
            moments, rates = r7_samples(u, amplitudes(u, rule), pair_overlaps(w, pairs), pairs)
            np.testing.assert_allclose(actual["rate"], rates.mean(axis=0), atol=1e-14)
            np.testing.assert_allclose(actual["se"], rates.std(axis=0, ddof=1) / np.sqrt(101), atol=1e-14)
            np.testing.assert_allclose(actual["moments"], moments.mean(axis=0), atol=1e-14)

    def test_replicate_summary_separates_conditional_and_between_state_uncertainty(self):
        empirical = np.array([[[1., 2.], [100., 200.]], [[3., 6.], [300., 600.]]])
        predicted = empirical * 2
        errors = np.full_like(empirical, 0.5)
        summary = summarize_replicates(empirical, errors * 2, predicted, errors)
        np.testing.assert_allclose(summary["empirical_se"], 1 / np.sqrt(2))
        np.testing.assert_allclose(summary["empirical_between_replicate_se"], [[1, 2], [100, 200]])
        np.testing.assert_allclose(summary["theory_mc_se"], 0.5 / np.sqrt(2))
        np.testing.assert_allclose(summary["theory_between_replicate_se"], [[2, 4], [200, 400]])

    def test_display_sampling_preserves_identities_across_filters_and_panels(self):
        points = [dict(rule=name, nd=100, fork_steps=length, stage=start, seed=seed,
                       r=0, s=1, empirical=seed, theory=start)
                  for name in ("nwta", "variable_target") for length in (20, 50)
                  for start in (0, 100) for seed in range(10)]
        chosen = subsample_points(points, 3, 4)
        self.assertEqual(len(chosen), 12)
        self.assertEqual(chosen, subsample_points(points[::-1], 3, 4))
        subset = [p for p in points if p["rule"] == "nwta"]
        self.assertEqual([p for p in chosen if p["rule"] == "nwta"], subsample_points(subset, 3, 4))
        changed = [dict(p, empirical=-1000, theory=9999) for p in points]
        keys = ("rule", "fork_steps", "stage", "seed", "r", "s")
        identities = lambda rows: [tuple(row[key] for key in keys) for row in rows]
        self.assertEqual(identities(chosen), identities(subsample_points(changed, 3, 4)))

    def test_recorded_weights_match_sequential_training_and_independent_streams(self):
        rule = Rule("softmax_int", 3, 8, eta=0.8, beta_select=0.2)
        initial = initialize_weights(stream_key(0, 3, "shared", 1), rule, jnp.float64)
        pairs = np.array([[0, 1], [1, 2]])
        times, midpoints = np.arange(7), np.array([1, 4])
        paths = []
        for seed in (2, 7):
            key = stream_key(seed, 3, "shared", 2)
            path, weights, final = train_replicate(initial, pairs, times, midpoints, key, rule, 2)
            np.testing.assert_array_equal(path[0], pair_overlaps(np.asarray(initial), pairs))
            for t, actual in zip(midpoints, weights):
                expected = train_segment(initial, key, 0, rule=rule, condition="shared", steps=int(t))
                np.testing.assert_allclose(actual, expected, atol=1e-14)
                np.testing.assert_allclose(np.linalg.norm(actual, axis=1), 1, atol=1e-14)
            expected = train_segment(initial, key, 0, rule=rule, condition="shared", steps=6)
            np.testing.assert_allclose(final, expected, atol=1e-14)
            paths.append(path)
        self.assertFalse(np.array_equal(paths[0][1:], paths[1][1:]))

    def test_forks_reset_to_frozen_start_and_report_sample_se_independent_of_batching(self):
        rule = Rule("variable_target", 3, 8, n=1, b=0.4, kappa=0.8)
        initial = initialize_weights(stream_key(0, 3, "shared", 1), rule, jnp.float64)
        saved_initial = np.asarray(initial).copy()
        pairs = np.array([[0, 1], [1, 2]])
        config, _ = resolve_config(self.config())
        keys = [np.asarray(fork_key(config["sampling"], rule, seed, stage, steps))
                for seed, stage, steps in ((2, 0, 1), (7, 0, 1), (2, 3, 1), (2, 0, 3))]
        self.assertEqual(len({key.tobytes() for key in keys}), 4)
        for steps in (1, 3):
            key = fork_key(config["sampling"], rule, 2, 3, steps)
            actual = np.asarray(fork_rates(initial, jnp.asarray(pairs), key, jnp.arange(7, dtype=jnp.uint32),
                                           rule=rule, steps=steps))
            expected = []
            for index in range(7):
                end = train_segment(initial, indexed_key(key, index), 0, rule=rule, condition="shared", steps=steps)
                expected.append(rule.ns / steps * (pair_overlaps(np.asarray(end), pairs) - pair_overlaps(saved_initial, pairs)))
            np.testing.assert_allclose(actual, expected, atol=1e-14)
            for batch_size in (1, 3, 7):
                measured = measure_forks(initial, pairs, key, rule, 7, steps, batch_size)
                np.testing.assert_allclose(measured["mean"], np.mean(expected, axis=0), atol=1e-14)
                np.testing.assert_allclose(measured["se"], np.std(expected, axis=0, ddof=1) / np.sqrt(7), atol=1e-14)
        np.testing.assert_array_equal(initial, saved_initial)

    def test_cli_saved_training_reanalysis_and_plots(self):
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()):
            root = Path(temporary)
            config_path, output = root / "config.json", root / "run"
            config_path.write_text(json.dumps(self.config()))
            self.assertEqual(main(["--config", str(config_path), "--output", str(output), "--phase", "train"]), 0)
            self.assertFalse(list(output.glob("analysis_*")))
            config, groups, points, summaries, analysis = load_run(output)
            self.assertIsNone(analysis)
            self.assertEqual(points, [])
            self.assertEqual(len(groups[2]["trajectories"]), 2)
            files = list((output / "training").rglob("*npz"))
            original = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
            self.assertEqual(main(["--run", str(output), "--theory-samples", "32"]), 0)
            cached = list((output / "fork_measurements").rglob("*.npz"))
            cached_hashes = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in cached}
            with patch("theory_check.fig2.run.measure_forks", side_effect=AssertionError("Forks must be reused")):
                self.assertEqual(main(["--run", str(output), "--theory-samples", "64"]), 0)
            self.assertEqual(cached_hashes, {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in cached})
            self.assertEqual(len(list(output.glob("analysis_*"))), 2)
            self.assertEqual(original, {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in files})
            _, groups, points, summaries, analysis = load_run(output)
            self.assertEqual(len(points), 2 * 2 * 3 * 2)
            self.assertEqual(len(summaries), 2 * 3 * 2)
            self.assertEqual(json.loads((analysis / "metadata.json").read_text())["sampling"]["theory_samples"], 64)
            for row in points:
                cache_root = output / json.loads((analysis / "fork_cache.json").read_text())["path"]
                path = cache_root / f"{row['rule']}_nd2" / f"seed{row['seed']}" / f"t{row['stage']}_steps{row['fork_steps']}.npz"
                with np.load(path) as saved:
                    self.assertAlmostEqual(row["empirical"], saved["mean"][0])
                    self.assertAlmostEqual(row["empirical_se"], saved["se"][0])
                same_state = [p for p in points if (p["rule"], p["seed"], p["stage"]) ==
                              (row["rule"], row["seed"], row["stage"])]
                self.assertEqual(len({p["theory"] for p in same_state}), 1)
            # Theory is evaluated at the exact saved start, not any fork's midpoint.
            with patch("theory_check.fig2.run.estimate_rates", wraps=estimate_rates) as estimate:
                main(["--run", str(output), "--theory-samples", "8"])
            for call, (rule, seed, stage) in zip(estimate.call_args_list,
                    ((r, seed, t) for r in config["rules"] for seed in config["seeds"] for t in config["stages"])):
                with np.load(output / "training" / f"{rule['name']}_nd2" / f"seed{seed}" / "checkpoints.npz") as saved:
                    np.testing.assert_array_equal(call.args[0], saved["weights"][np.flatnonzero(saved["times"] == stage)[0]])
            filtered = load_run(output, rules=["nwta"])
            self.assertEqual(set(filtered[1][2]["trajectories"]), {"nwta"})
            with self.assertRaises(ValueError):
                load_run(output, rules=["missing"])
            for extra in ([], ["--fork-steps", "2"], ["--fork-steps", "0"]):
                rejected_output = root / "rejected_plots"
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as failure:
                    plot_main([str(output), "--output", str(rejected_output), *extra])
                self.assertEqual(failure.exception.code, 2)
                self.assertFalse(rejected_output.exists())
            with patch("plot_scripts.theory_fig2.plot_overlaps.comparison_panel", wraps=comparison_panel) as panel:
                self.assertEqual(plot_main([str(output), "--analysis", str(analysis), "--fork-steps", "1",
                                            "--max-points", "2", "--per-pair"]), 0)
            self.assertEqual(panel.call_count, 4)
            for call in panel.call_args_list:
                plotted = call.args[1] + call.args[2]
                self.assertEqual(len({row["rule"] for row in plotted}), 1)
                self.assertEqual({row["fork_steps"] for row in plotted}, {1})
                self.assertEqual(call.args[6], stage_color_mapping(config["stages"]))
            figures = analysis / "figures"
            for name in ("trajectories_nd2", "r7_nd2_steps1", "r7_by_pair_nd2_nwta_steps1",
                         "r7_by_pair_nd2_variable_target_steps1"):
                for suffix in ("png", "pdf"):
                    self.assertGreater((figures / f"{name}.{suffix}").stat().st_size, 100)
            self.assertFalse(list(figures.glob("*steps3*")))
            options = json.loads((figures / "plot_options.json").read_text())
            self.assertEqual(options["fork_steps"], 1)
            self.assertEqual(options["r7_stage_colors"], {str(t): c for t, c in stage_color_mapping(config["stages"]).items()})


if __name__ == "__main__":
    unittest.main()
