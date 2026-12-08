"""Train shared-input Figure 2 trajectories and evaluate local R7 rates.

    python theory_check/fig2/run.py --config theory_check/fig2/config.example.json
    python theory_check/fig2/run.py --config CONFIG --phase train
    python theory_check/fig2/run.py --run RUN_DIRECTORY --theory-samples 200000

The last command uses saved frozen checkpoints and reuses completed fork
measurements. Each analysis is saved separately beneath the run.
"""

import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import jax
import jax.numpy as jnp
import numpy as np

from theory_check.fig2.statistics import (
    MOMENT_NAMES, estimate_rates, pair_overlaps, summarize_replicates,
)
from theory_check.fig2.forks import measure_forks
from theory_check.common.config import (
    positive_integer, resolve_condition, resolve_dtype, resolve_rules, validate_indices,
)
from theory_check.common.runtime import stream_key, write_json
from theory_check.common.spherical import RULE_NAMES, indexed_key, initialize_weights, train_segment


DEFAULT_OUTPUT = "/media/fangxu/T7/dendritic_computation/theory_fig2"
DEFAULT_SAMPLING = dict(num_pairs=6, theory_samples=100000, theory_batch_size=4096,
                        theory_seed=1729, train_chunk_steps=256, forks=50000,
                        fork_steps=[1, 10, 20], fork_batch_size=32, fork_seed=2718)
DEFAULT_STAGES = [0, 50, 100, 200, 500, 1000, 2000, 4000, 6000]


def integer_list(values, name, minimum):
    """Validate distinct integer sampling choices and return a stable ordering."""
    if not isinstance(values, list) or not values:
        raise ValueError(f"{name} must be a nonempty list")
    for value in values:
        positive_integer(value, name, minimum)
        if value >= 2**32:
            raise ValueError(f"{name} must fit uint32 stream indices")
    if len(set(values)) != len(values):
        raise ValueError(f"{name} must contain unique values")
    return sorted(values)


def resolve_sampling(raw):
    """Validate training, independent fork, and Gaussian integration controls."""
    if not isinstance(raw, dict) or set(raw) - set(DEFAULT_SAMPLING):
        raise ValueError("Unknown sampling option or sampling is not an object")
    sampling = {**DEFAULT_SAMPLING, **raw}
    sampling["fork_steps"] = integer_list(sampling["fork_steps"], "fork_steps", 1)
    for name, value in sampling.items():
        if name == "fork_steps":
            continue
        minimum = 0 if name.endswith("seed") else 2 if name in ("forks", "theory_samples") else 1
        positive_integer(value, name, minimum)
        if name in ("forks", "fork_seed", "theory_seed") and value >= 2**32:
            raise ValueError(f"{name} must fit uint32 stream indices")
    return sampling


def resolve_config(raw):
    """Validate a Figure 1-style rule interface and prespecified Figure 2 schedule."""
    if not isinstance(raw, dict):
        raise ValueError("Configuration must be a JSON object")
    allowed = {"nd", "n", "rules", "dtype", "output_root", "condition", "seeds",
               "init_seed", "pair_seed", "pairs", "training_steps", "record_every",
               "stages", "sampling"}
    if set(raw) - allowed:
        raise ValueError(f"Unknown configuration keys: {sorted(set(raw) - allowed)}")
    # Both figures share learning-parameter and stream validation.
    base = {key: raw[key] for key in ("nd", "n", "rules", "dtype", "condition", "seeds") if key in raw}
    base.setdefault("condition", "shared")
    base.setdefault("seeds", list(range(20)))
    condition = resolve_condition(base)
    validate_indices(base["seeds"], "seeds")
    dtype = resolve_dtype(base)
    rules = resolve_rules(base)
    resolved = dict(condition=condition, dtype=dtype, seeds=base["seeds"],
                    rules=[asdict(rule) for rule in rules])
    if resolved["condition"] != "shared":
        raise ValueError("Figure 2 supports fully shared inputs only")
    if any(rule.is_decay for rule in rules):
        raise ValueError("Figure 2 R7 supports spherical rules only; disable *_decay entries")
    if any(rule.nd < 2 for rule in rules):
        raise ValueError("Figure 2 needs nd >= 2 for off-diagonal pairs")
    if len(resolved["seeds"]) < 2:
        raise ValueError("Use at least two independent training-sequence seeds")
    config = {key: resolved[key] for key in ("condition", "dtype", "rules", "seeds")}
    config["output_root"] = str(raw.get("output_root", DEFAULT_OUTPUT))
    for name, default in (("init_seed", 0), ("pair_seed", 1)):
        config[name] = positive_integer(raw.get(name, default), name, 0)
        if config[name] >= 2**32:
            raise ValueError(f"{name} must fit uint32")
    for name, default in (("training_steps", 6000), ("record_every", 10)):
        config[name] = positive_integer(raw.get(name, default), name)
    if config["training_steps"] >= 2**32:
        raise ValueError("training_steps must fit uint32 stream indices")
    config["stages"] = integer_list(raw.get("stages", DEFAULT_STAGES), "stages", 0)
    if config["stages"][-1] > config["training_steps"]:
        raise ValueError("Every frozen stage must be within training_steps")
    config["sampling"] = resolve_sampling(raw.get("sampling", {}))
    pairs = raw.get("pairs")
    if pairs is not None:
        if not isinstance(pairs, list) or not pairs:
            raise ValueError("pairs must be a nonempty list of [r, s], or omitted")
        normalized = []
        for pair in pairs:
            if not isinstance(pair, list) or len(pair) != 2:
                raise ValueError("Each pair must be [r, s] with zero-based dendrite indices")
            for index in pair:
                positive_integer(index, "pair index", 0)
            r, s = sorted(pair)
            if r == s or s >= min(rule.nd for rule in rules):
                raise ValueError("Pairs must be off-diagonal and valid for every enabled architecture")
            normalized.append([r, s])
        if len({tuple(pair) for pair in normalized}) != len(normalized):
            raise ValueError("Pairs must be distinct, including reversed duplicates")
        pairs = normalized
    config["pairs"] = pairs
    return config, rules


def recording_schedule(config):
    """Record ordinary trajectories and exact starting states for hypothetical forks."""
    times = set(range(0, config["training_steps"] + 1, config["record_every"]))
    times.add(config["training_steps"])
    times.update(config["stages"])
    return np.array(sorted(times)), np.asarray(config["stages"], dtype=int)


def select_pairs(config, nd):
    """Use explicit identities or uniform distinct unordered pairs, before training."""
    if config["pairs"] is not None:
        return np.asarray(config["pairs"], dtype=int)
    candidates = np.column_stack(np.triu_indices(nd, k=1))
    count = min(config["sampling"]["num_pairs"], len(candidates))
    rng = np.random.default_rng([config["pair_seed"], nd])
    return candidates[rng.choice(len(candidates), size=count, replace=False)]


def replicate_path(output, rule, seed):
    """Stable storage identity for a rule and independent training stream."""
    return output / "training" / f"{rule.name}_nd{rule.nd}" / f"seed{seed}"


def train_replicate(initial, pairs, times, stages, key, rule, chunk_steps):
    """Train one sequence; retain overlaps and weights at the frozen start stages."""
    w = initial
    previous = 0
    trajectories, checkpoints = [], []
    frozen_stages = set(stages.tolist())
    for t in times:
        while previous < t:
            steps = min(chunk_steps, int(t - previous))
            w = train_segment(w, key, previous, rule=rule, condition="shared", steps=steps)
            previous += steps
        weights = np.asarray(w)
        if not np.isfinite(weights).all():
            raise FloatingPointError("Training produced nonfinite weights")
        trajectories.append(pair_overlaps(weights, pairs))
        if t in frozen_stages:
            checkpoints.append(weights.copy())
    return np.asarray(trajectories), np.asarray(checkpoints), np.asarray(w)


def train_experiment(config, rules, output):
    """Save a common random initialization, then independent trajectories per rule."""
    dtype = jnp.float64 if config["dtype"] == "float64" else jnp.float32
    times, stages = recording_schedule(config)
    np.savez_compressed(output / "schedule.npz", times=times, stages=stages)
    initializations = {}
    for rule in rules:
        if rule.nd not in initializations:
            w = initialize_weights(stream_key(config["init_seed"], rule.nd, "shared", 1), rule, dtype)
            pairs = select_pairs(config, rule.nd)
            initializations[rule.nd] = (w, pairs)
            np.savez_compressed(output / f"initialization_nd{rule.nd}.npz", weights=np.asarray(w),
                                pairs=pairs, initial_overlaps=pair_overlaps(np.asarray(w), pairs))
        initial, pairs = initializations[rule.nd]
        all_trajectories = []
        for seed in config["seeds"]:
            print(f"Training {rule.name} / nd={rule.nd} / seed={seed}", flush=True)
            # Initialization and training use separate stream domains; input streams
            # are paired across rules, but independent across replicate seeds.
            key = stream_key(seed, rule.nd, "shared", 2)
            trajectory, checkpoints, final = train_replicate(
                initial, pairs, times, stages, key, rule, config["sampling"]["train_chunk_steps"])
            directory = replicate_path(output, rule, seed)
            directory.mkdir(parents=True)
            np.savez_compressed(directory / "trajectory.npz", times=times, overlaps=trajectory)
            np.savez_compressed(directory / "checkpoints.npz", times=stages,
                                weights=checkpoints, final_weights=final)
            write_json(directory / "complete.json", {"complete": True, "seed": seed, "rule": asdict(rule)})
            all_trajectories.append(trajectory)
        values = np.asarray(all_trajectories)
        np.savez_compressed(replicate_path(output, rule, config["seeds"][0]).parent / "summary.npz",
                            times=times, mean=values.mean(axis=0), std=values.std(axis=0, ddof=1),
                            count=len(values))
    write_json(output / "training_complete.json", {"complete": True})


def write_rows(path, rows):
    """Write a portable table retaining replicate, stage, fork, and pair identities."""
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fork_key(sampling, rule, seed, stage, steps):
    """Separate forks from training, pairing streams across compatible rules."""
    key = stream_key(sampling["fork_seed"], rule.nd, "shared", 3)
    for value in (seed, stage, steps):
        key = indexed_key(key, value)
    return key


def fork_cache_directory(output, sampling):
    """Identify reusable fork estimates independently of Gaussian MC settings."""
    identity = dict(version=1, forks=sampling["forks"], fork_seed=sampling["fork_seed"])
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    directory = output / "fork_measurements" / digest
    directory.mkdir(parents=True, exist_ok=True)
    if not (directory / "metadata.json").exists():
        write_json(directory / "metadata.json", dict(identity, fork_batch_size=sampling["fork_batch_size"],
                   reference="Ns / fork_steps * (Q_endpoint - Q_frozen_start)"))
    return directory


def cached_forks(cache, w, pairs, sampling, rule, seed, stage, steps):
    """Save each completed state/length measurement atomically for later analyses."""
    directory = cache / f"{rule.name}_nd{rule.nd}" / f"seed{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"t{stage}_steps{steps}.npz"
    if path.exists():
        with np.load(path) as saved:
            return {name: saved[name] for name in ("mean", "se", "std")}
    print(f"Forks {rule.name} / seed={seed} / t={stage} / steps={steps} / K={sampling['forks']}", flush=True)
    result = measure_forks(w, pairs, fork_key(sampling, rule, seed, stage, steps), rule,
                           sampling["forks"], steps, sampling["fork_batch_size"])
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **result, stage=stage, fork_steps=steps, forks=sampling["forks"],
                        pairs=pairs, initial_overlaps=pair_overlaps(w, pairs))
    temporary.replace(path)
    return result


def analyze_replicate(config, rule, seed, output, analysis, cache, sampling, pairs):
    """Compare conditional fork means and Gaussian R7 at the identical starting W."""
    directory = replicate_path(output, rule, seed)
    if not (directory / "complete.json").exists():
        raise ValueError(f"Incomplete training replicate: {directory}")
    with np.load(directory / "checkpoints.npz") as saved:
        stages, weights = saved["times"], saved["weights"]
    if not np.array_equal(stages, config["stages"]):
        raise ValueError("Saved frozen stages do not match the training configuration")
    shape = (len(sampling["fork_steps"]), len(stages), len(pairs))
    empirical, empirical_se = np.empty(shape), np.empty(shape)
    rates, errors, moments, initial = [], [], [], []
    for ti, (t, w) in enumerate(zip(stages, weights)):
        print(f"R7 at frozen start: {rule.name} / seed={seed} / t={t}", flush=True)
        rng = np.random.default_rng([sampling["theory_seed"], RULE_NAMES.index(rule.name),
                                     rule.nd, seed, int(t)])
        result = estimate_rates(w, rule, pairs, rng, sampling["theory_samples"], sampling["theory_batch_size"])
        rates.append(result["rate"])
        errors.append(result["se"])
        moments.append(result["moments"])
        initial.append(pair_overlaps(w, pairs))
        for li, steps in enumerate(sampling["fork_steps"]):
            measured = cached_forks(cache, w, pairs, sampling, rule, seed, int(t), steps)
            empirical[li, ti], empirical_se[li, ti] = measured["mean"], measured["se"]
    # The same starting-state theory applies to every fork length. Longer forks
    # may deviate through finite-duration bias; never move theory to their endpoints.
    predicted, predicted_se = np.broadcast_to(rates, shape), np.broadcast_to(errors, shape)
    target = analysis / f"{rule.name}_nd{rule.nd}"
    target.mkdir(exist_ok=True)
    np.savez_compressed(target / f"seed{seed}.npz", stages=stages, fork_steps=sampling["fork_steps"],
                        forks=sampling["forks"], initial_overlaps=initial, pairs=pairs,
                        rate=rates, se=errors, moments=moments, moment_names=MOMENT_NAMES,
                        empirical=empirical, empirical_se=empirical_se,
                        predicted=predicted, predicted_se=predicted_se)
    points = []
    for li, steps in enumerate(sampling["fork_steps"]):
        for ti, t in enumerate(stages):
            for pi, (r, s) in enumerate(pairs):
                points.append(dict(rule=rule.name, nd=rule.nd, ns=rule.ns, seed=seed,
                                   r=int(r), s=int(s), stage=int(t), fork_steps=steps, forks=sampling["forks"],
                                   initial_overlap=initial[ti][pi], empirical=empirical[li, ti, pi],
                                   empirical_se=empirical_se[li, ti, pi], theory=predicted[li, ti, pi],
                                   theory_mc_se=predicted_se[li, ti, pi]))
    return points, (empirical, empirical_se, predicted, predicted_se)


def analyze_experiment(config, rules, output, analysis, sampling):
    """Measure independent forks and R7 at each saved starting state."""
    if not (output / "training_complete.json").exists():
        raise ValueError("Training is incomplete; a complete training run is required")
    cache = fork_cache_directory(output, sampling)
    write_json(analysis / "fork_cache.json", {"path": str(cache.relative_to(output))})
    points, summaries = [], []
    for rule in rules:
        with np.load(output / f"initialization_nd{rule.nd}.npz") as initialization:
            pairs = initialization["pairs"]
        measurements = []
        for seed in config["seeds"]:
            rows, measured = analyze_replicate(config, rule, seed, output, analysis, cache, sampling, pairs)
            points.extend(rows)
            measurements.append(measured)
        summary = summarize_replicates(*(np.stack(values) for values in zip(*measurements)))
        for li, steps in enumerate(sampling["fork_steps"]):
            for ti, stage in enumerate(config["stages"]):
                for pi, (r, s) in enumerate(pairs):
                    summaries.append(dict(rule=rule.name, nd=rule.nd, ns=rule.ns, r=int(r), s=int(s),
                                          stage=stage, fork_steps=steps, forks=sampling["forks"],
                                          replicates=len(config["seeds"]),
                                          **{name: values[li, ti, pi] for name, values in summary.items()}))
    write_rows(analysis / "points.csv", points)
    write_rows(analysis / "summary.csv", summaries)
    write_json(analysis / "complete.json", {"complete": True})


def provenance():
    """Record the software and source state for training or a later analysis."""
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, check=False)
    return dict(python=platform.python_version(), numpy=np.__version__, jax=jax.__version__,
                devices=[str(device) for device in jax.devices()], git_revision=revision.stdout.strip(),
                git_status=status.stdout, started_utc=datetime.now(timezone.utc).isoformat())


def timestamp():
    """Use sortable UTC timestamps for separate training and analysis versions."""
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")


def main(argv=None):
    """Validate first; create immutable training runs and separate analysis versions."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path, help="New Figure 2 experiment configuration")
    source.add_argument("--run", type=Path, help="Analyze saved starting states, reusing completed fork estimates")
    parser.add_argument("--phase", choices=("all", "train"), default="all", help="For a new --config run")
    parser.add_argument("--output", type=Path, help="New run directory; must not exist")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--theory-samples", type=int)
    parser.add_argument("--theory-seed", type=int)
    parser.add_argument("--forks", type=int, help="Independent forks per frozen state and length")
    parser.add_argument("--fork-steps", type=int, nargs="+", help="Updates per fork, e.g. 1 10 20")
    parser.add_argument("--fork-seed", type=int)
    args = parser.parse_args(argv)
    try:
        if args.run:
            if args.output or args.phase != "all":
                raise ValueError("--output and --phase train are only supported with --config")
            output = args.run.resolve()
            saved = json.loads((output / "config.json").read_text())
            # Stored rules use resolved ns and optional null parameters. Rebuild
            # the public interface and revalidate before reading training arrays.
            raw = dict(saved, rules=[{k: v for k, v in rule.items() if k != "ns" and v is not None}
                                     for rule in saved["rules"]])
            config, rules = resolve_config(raw)
        else:
            raw = json.loads(args.config.read_text())
            for name in ("theory_samples", "theory_seed", "forks", "fork_steps", "fork_seed"):
                if getattr(args, name) is not None:
                    raw.setdefault("sampling", {})[name] = getattr(args, name)
            config, rules = resolve_config(raw)
            output = args.output or Path(config["output_root"]) / f"fig2_{timestamp()}"
        sampling = dict(config["sampling"])
        for name in ("theory_samples", "theory_seed", "forks", "fork_steps", "fork_seed"):
            if getattr(args, name) is not None:
                sampling[name] = getattr(args, name)
        sampling = resolve_sampling(sampling)
        if args.validate_only:
            print(json.dumps(dict(config, sampling=sampling), indent=2))
            return 0
        jax.config.update("jax_enable_x64", config["dtype"] == "float64")
        if not args.run:
            output.mkdir(parents=True, exist_ok=False)
            write_json(output / "config.json", config)
            write_json(output / "environment.json", provenance())
            write_json(output / "protocol.json", dict(
                schema_version=2, inputs="independent standard Gaussian patterns, shared across dendrites",
                initialization="one random unit-norm W0 per architecture, shared across rules and replicates",
                theory_state="actual frozen starting weights; shared by all forks at a checkpoint",
                empirical="Ns / fork_steps * mean(Q_fork_endpoint - Q_frozen_start)",
                pair_indices="zero-based unordered distinct pairs",
                trajectory_spread="sample standard deviation across training replicates (ddof=1)"))
            print(f"Output: {output}", flush=True)
            train_experiment(config, rules, output)
        if args.phase == "all":
            if not (output / "training_complete.json").exists():
                raise ValueError("Training is incomplete; cannot evaluate theory")
            analysis = output / f"analysis_{timestamp()}"
            analysis.mkdir()
            write_json(analysis / "metadata.json", dict(sampling=sampling, environment=provenance(),
                       reference="spherical R7 at individual frozen starting weights",
                       empirical_uncertainty="sample SE across independent forks; summary SE propagated conditional on saved states",
                       theory_uncertainty="MC SE conditional on saved states; between-state SE saved separately"))
            analyze_experiment(config, rules, output, analysis, sampling)
            print(f"Analysis: {analysis}", flush=True)
    except (ValueError, OSError, FloatingPointError) as exc:
        parser.exit(2, f"error: {exc}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
