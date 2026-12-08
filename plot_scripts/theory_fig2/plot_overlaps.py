"""Plot Figure 2 selected-pair trajectories and local R7 comparisons.

    python plot_scripts/theory_fig2/plot_overlaps.py RUN_DIRECTORY --fork-steps 10
    python plot_scripts/theory_fig2/plot_overlaps.py RUN_DIRECTORY --fork-steps 10 --rules nwta --per-pair

Uses the latest completed analysis by default. Training-only runs can be plotted
before numerical theory is computed. No collective-order-parameter plots or
integrated theoretical trajectories are produced.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from plot_scripts.theory_fig1.plot_coefficients import COLORS, LABELS, MARKERS


def read_table(path):
    """Read result tables without requiring simulation dependencies."""
    integer_fields = {"nd", "ns", "seed", "r", "s", "stage", "fork_steps", "forks", "replicates"}
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key, value in row.items():
            if key != "rule":
                row[key] = int(value) if key in integer_fields else float(value)
                if not np.isfinite(row[key]):
                    raise ValueError(f"Nonfinite {key} in {path}")
    return rows


def load_run(root, rules=None, exclude=(), analysis=None):
    """Load completed training and an optional completed analysis of the same run."""
    root = root.resolve()
    if not (root / "training_complete.json").exists():
        raise ValueError("A completed Figure 2 training run is required")
    config = json.loads((root / "config.json").read_text())
    available = {rule["name"] for rule in config["rules"]}
    requested = set(rules) if rules is not None else available
    if requested - available or set(exclude) - available:
        raise ValueError("Rule filters contain names absent from this run")
    selected = requested - set(exclude)
    if not selected:
        raise ValueError("No rules selected")
    if analysis is None:
        candidates = sorted(path for path in root.glob("analysis_*") if (path / "complete.json").exists())
        analysis = candidates[-1] if candidates else None
    else:
        analysis = analysis.resolve()
        if analysis.parent != root or not (analysis / "complete.json").exists():
            raise ValueError("--analysis must be a completed analysis directory inside this run")
    groups = {}
    for rule in config["rules"]:
        if rule["name"] not in selected:
            continue
        nd = rule["nd"]
        if nd not in groups:
            with np.load(root / f"initialization_nd{nd}.npz") as initial:
                groups[nd] = dict(pairs=initial["pairs"], initial=initial["initial_overlaps"],
                                  ns=rule["ns"], trajectories={})
        values = []
        for seed in config["seeds"]:
            directory = root / "training" / f"{rule['name']}_nd{nd}" / f"seed{seed}"
            if not (directory / "complete.json").exists():
                raise ValueError(f"Incomplete replicate: {directory}")
            with np.load(directory / "trajectory.npz") as saved:
                times, overlaps = saved["times"], saved["overlaps"]
            group = groups[nd]
            if "times" in group and not np.array_equal(group["times"], times):
                raise ValueError("Training replicates have different recording grids")
            if overlaps.shape != (len(times), len(group["pairs"])) or not np.isfinite(overlaps).all():
                raise ValueError(f"Invalid trajectory: {directory}")
            if not np.array_equal(overlaps[0], group["initial"]):
                raise ValueError(f"Training replicate does not share the saved initial overlaps: {directory}")
            group["times"] = times
            values.append(overlaps)
        groups[nd]["trajectories"][rule["name"]] = np.asarray(values)
    points = read_table(analysis / "points.csv") if analysis else []
    summaries = read_table(analysis / "summary.csv") if analysis else []
    return config, groups, [p for p in points if p["rule"] in selected], [p for p in summaries if p["rule"] in selected], analysis


def decorate(ax):
    """Apply the same unobtrusive axis styling throughout Figure 2."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)


def save_figure(fig, output, name):
    """Export both publication and preview formats, then release the figure."""
    import matplotlib.pyplot as plt

    for extension in ("pdf", "png"):
        fig.savefig(output / f"{name}.{extension}", bbox_inches="tight", dpi=180)
    plt.close(fig)


def trajectory_plot(group, nd, output, std_band=True):
    """Show all replicate paths and their sample mean/spread for each fixed pair."""
    import matplotlib.pyplot as plt

    count = len(group["pairs"])
    columns = min(3, count)
    fig, axes = plt.subplots(int(np.ceil(count / columns)), columns, squeeze=False,
                             figsize=(4 * columns, 3 * int(np.ceil(count / columns))),
                             sharex=True, sharey=True, layout="constrained")
    time = group["times"] / group["ns"]
    for index, ((r, s), ax) in enumerate(zip(group["pairs"], axes.flat)):
        for name, values in group["trajectories"].items():
            paths = values[:, :, index]
            mean, std = paths.mean(axis=0), paths.std(axis=0, ddof=1)
            ax.plot(time, paths.T, color=COLORS[name], alpha=0.16, linewidth=0.45)
            if std_band:
                ax.fill_between(time, mean - std, mean + std, color=COLORS[name], alpha=0.12)
            ax.plot(time, mean, color=COLORS[name], linewidth=1.8, label=LABELS[name])
        ax.set(title=f"Pair ({r}, {s}); Q(0)={group['initial'][index]:.4f}",
               xlabel=r"$s=t/N_s$", ylabel=r"$Q_{rs}$")
        decorate(ax)
    for ax in list(axes.flat)[count:]:
        ax.set_visible(False)
    axes.flat[0].legend(frameon=False, fontsize=8)
    replicates = len(next(iter(group["trajectories"].values())))
    fig.suptitle(f"Selected-pair trajectories: Nd={nd}, Ns={group['ns']}, K={replicates}\n"
                 + ("Thin: replicates; thick: mean; shading: ±1 sample SD" if std_band else "Thin: replicates; thick: mean"), fontsize=10)
    save_figure(fig, output, f"trajectories_nd{nd}")


def comparison_limits(points, summaries, error_bars):
    """Share limits across rule panels and optional pair panels for the selected fork length."""
    values = []
    for row in points:
        for value, error in ((row["theory"], row["theory_mc_se"]), (row["empirical"], row["empirical_se"])):
            width = error if error_bars else 0
            values.extend((value - width, value + width))
    for row in summaries:
        for value, error in ((row["theory_mean"], row["theory_mc_se"]),
                             (row["empirical_mean"], row["empirical_se"])):
            width = error if error_bars else 0
            values.extend((value - width, value + width))
    low, high = min([0, *values]), max([0, *values])
    padding = max((high - low) * 0.06, 1e-8)
    return low - padding, high + padding


def subsample_points(points, maximum, seed):
    """Cap displays per rule/architecture/length using only immutable identities.

    Select once so combined and pair-specific panels use the same observations.
    Hash ordering is independent of observed values, input order, and rule filters.
    """
    if maximum is None:
        return points
    groups = {}
    for row in points:
        groups.setdefault((row["rule"], row["nd"], row["fork_steps"]), []).append(row)

    def priority(row):
        identity = [seed] + [row[key] for key in ("rule", "nd", "fork_steps", "stage", "seed", "r", "s")]
        return hashlib.sha256(json.dumps(identity).encode()).digest()

    return [row for key in sorted(groups) for row in sorted(groups[key], key=priority)[:maximum]]


def select_fork_length(points, summaries, steps):
    """Select exactly one saved fork length before scaling axes or sampling points."""
    if steps is not None and steps < 1:
        raise ValueError("--fork-steps must be positive")
    if not points:
        return points, summaries
    available = sorted({row["fork_steps"] for row in points})
    if steps is None:
        raise ValueError(f"Specify one --fork-steps value for R7 plots; available: {available}")
    groups = {(row["rule"], row["nd"]) for row in points}
    selected = [row for row in points if row["fork_steps"] == steps]
    missing = groups - {(row["rule"], row["nd"]) for row in selected}
    if missing:
        raise ValueError(f"fork_steps={steps} is unavailable for {sorted(missing)}; saved lengths: {available}")
    return selected, [row for row in summaries if row["fork_steps"] == steps]


def stage_color_mapping(stages):
    """Assign ordered discrete colors using the full stage list, stable across rule filters."""
    from matplotlib import colormaps
    from matplotlib.colors import to_hex

    stages = sorted(set(stages))
    positions = np.linspace(0.05, 0.90, len(stages)) if len(stages) > 1 else [0.5]
    return {int(stage): to_hex(colormaps["viridis"](position)) for stage, position in zip(stages, positions)}


def comparison_panel(ax, points, summaries, pairs, limits, options, stage_colors):
    """Draw one rule, with stage-colored conditional estimates and state averages."""
    for stage, color in stage_colors.items():
        stage_points = [row for row in points if row["stage"] == stage]
        stage_summaries = [row for row in summaries if row["stage"] == stage]
        for pi, (r, s) in enumerate(pairs):
            selected = [row for row in stage_points if (row["r"], row["s"]) == (r, s)]
            if selected:
                ax.errorbar([row["theory"] for row in selected], [row["empirical"] for row in selected],
                            xerr=[row["theory_mc_se"] for row in selected] if options.error_bars else None,
                            yerr=[row["empirical_se"] for row in selected] if options.error_bars else None,
                            fmt=MARKERS[pi % len(MARKERS)], markersize=options.point_size,
                            color=color, alpha=0.25, linewidth=0.5, linestyle="none")
            means = [row for row in stage_summaries if (row["r"], row["s"]) == (r, s)]
            if means:
                ax.errorbar([row["theory_mean"] for row in means], [row["empirical_mean"] for row in means],
                            xerr=[row["theory_mc_se"] for row in means] if options.error_bars else None,
                            yerr=[row["empirical_se"] for row in means] if options.error_bars else None,
                            fmt=MARKERS[pi % len(MARKERS)], color=color, markersize=4,
                            alpha=0.85, linewidth=0.7, linestyle="none")
    ax.plot(limits, limits, "k--", linewidth=0.8)
    ax.axhline(0, color="0.8", linewidth=0.5)
    ax.axvline(0, color="0.8", linewidth=0.5)
    ax.set(xlim=limits, ylim=limits, xlabel=r"Gaussian R7 at frozen start $G_{rs}(Q_t)$",
           ylabel=r"Fork mean $(N_s/\ell)\,\overline{\Delta Q_{rs}}$")
    ax.set_aspect("equal", adjustable="box")
    decorate(ax)


def stage_legend(fig, colors):
    """Label stage colors with actual ordinary-training update counts."""
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], color=color, linestyle="none", marker="o", markersize=5,
                      label=str(stage)) for stage, color in colors.items()]
    fig.legend(handles=handles, title="Fork stage t (learned patterns)", loc="outside lower center",
               ncol=min(6, len(handles)), frameon=False, fontsize=8, title_fontsize=8)


def comparison_plots(group, nd, points, summaries, output, options, stage_colors):
    """Plot one selected fork length with separate rule panels and shared limits."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    points = [row for row in points if row["nd"] == nd]
    summaries = [row for row in summaries if row["nd"] == nd]
    if not points:
        return
    points, summaries = select_fork_length(points, summaries, options.fork_steps)
    rules = [name for name in COLORS if any(row["rule"] == name for row in points)]
    limits = comparison_limits(points, summaries, options.error_bars)
    displayed = subsample_points(points, options.max_points, options.sample_seed)
    stages = {row["stage"] for row in points}
    colors = {stage: color for stage, color in stage_colors.items() if stage in stages}
    columns = min(3, len(rules))
    rows = int(np.ceil(len(rules) / columns))
    fig, axes = plt.subplots(rows, columns, squeeze=False,
                             figsize=(4.4 * columns, 4.1 * rows + 0.7), layout="constrained")
    for ax, name in zip(axes.flat, rules):
        comparison_panel(ax, [p for p in displayed if p["rule"] == name],
                         [p for p in summaries if p["rule"] == name],
                         group["pairs"], limits, options, colors)
        ax.set_title(LABELS[name], fontsize=10)
    for ax in list(axes.flat)[len(rules):]:
        ax.set_visible(False)
    handles = [Line2D([], [], color="0.4", linestyle="none", marker=MARKERS[i % len(MARKERS)],
                      markersize=4, label=f"({r}, {s})") for i, (r, s) in enumerate(group["pairs"])]
    axes.flat[len(rules) - 1].legend(handles=handles, title="Dendrite pair", frameon=False,
                                    fontsize=7, title_fontsize=8, loc="lower right")
    stage_legend(fig, colors)
    fig.suptitle(f"R7 comparison: Nd={nd}, ℓ={options.fork_steps} updates per fork\n"
                 "Faint: frozen states; bold: state averages; bars: ±1 SE", fontsize=10)
    save_figure(fig, output, f"r7_nd{nd}_steps{options.fork_steps}")
    if options.per_pair:
        for name in rules:
            count = len(group["pairs"])
            columns = min(3, count)
            rows = int(np.ceil(count / columns))
            fig, axes = plt.subplots(rows, columns, squeeze=False,
                                     figsize=(4 * columns, 3.7 * rows + 0.7), layout="constrained")
            for (r, s), ax in zip(group["pairs"], axes.flat):
                subset = [p for p in displayed if p["rule"] == name and (p["r"], p["s"]) == (r, s)]
                means = [p for p in summaries if p["rule"] == name and (p["r"], p["s"]) == (r, s)]
                comparison_panel(ax, subset, means, group["pairs"], limits, options, colors)
                ax.set_title(f"Pair ({r}, {s})", fontsize=10)
            for ax in list(axes.flat)[count:]:
                ax.set_visible(False)
            stage_legend(fig, colors)
            fig.suptitle(f"{LABELS[name]}: Nd={nd}, ℓ={options.fork_steps} updates per fork\n"
                         "Faint: frozen states; bold: state averages; bars: ±1 SE", fontsize=10)
            save_figure(fig, output, f"r7_by_pair_nd{nd}_{name}_steps{options.fork_steps}")


def main(argv=None):
    """Load complete results and save plot choices alongside exported figures."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--analysis", type=Path, help="Specific completed analysis directory; default: latest")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--fork-steps", type=int, help="One saved fork length to plot; required when R7 analysis is available")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--rules", nargs="+")
    selection.add_argument("--exclude-rules", nargs="+", default=[])
    parser.add_argument("--max-points", type=int, help="Display cap per rule/fork length; summaries retain all replicates")
    parser.add_argument("--sample-seed", type=int, default=0)
    parser.add_argument("--point-size", type=float, default=2)
    parser.add_argument("--no-error-bars", dest="error_bars", action="store_false")
    parser.add_argument("--no-std-band", dest="std_band", action="store_false")
    parser.add_argument("--per-pair", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.max_points is not None and args.max_points < 1:
            raise ValueError("--max-points must be positive")
        if args.sample_seed < 0 or not np.isfinite(args.point_size) or args.point_size <= 0:
            raise ValueError("Use a nonnegative sample seed and a positive finite point size")
        config, groups, points, summaries, analysis = load_run(args.run, args.rules, args.exclude_rules, args.analysis)
        points, summaries = select_fork_length(points, summaries, args.fork_steps)
        output = args.output or (analysis or args.run) / "figures"
        output.mkdir(parents=True, exist_ok=True)
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8})
        stage_colors = stage_color_mapping(config["stages"])
        for nd, group in groups.items():
            trajectory_plot(group, nd, output, args.std_band)
            comparison_plots(group, nd, points, summaries, output, args, stage_colors)
        options = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
        options.update(analysis=str(analysis) if analysis else None, trajectory_rule_colors=COLORS,
                       r7_stage_colors=stage_colors,
                       time_axis="s=t/Ns", error_bar_units="1 conditional SE (x: Gaussian MC, y: independent forks)", trajectory_band="1 sample SD")
        (output / "plot_options.json").write_text(json.dumps(options, indent=2) + "\n")
        print(f"Figures: {output}")
        if analysis is None:
            print("No completed theory analysis found; saved trajectory plots only.")
    except (ValueError, OSError) as exc:
        parser.exit(2, f"error: {exc}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
