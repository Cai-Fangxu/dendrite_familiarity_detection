# Plot Figure 2 results

The [Figure 2 experiment note](../../theory_check/fig2/README.md) documents the
protocol, equations, configuration, commands for training/reanalysis, and saved
arrays. The runner is `theory_check/fig2/run.py`; its starter configuration is
`theory_check/fig2/config.example.json`.

Plotting requires NumPy and Matplotlib and reads completed saved results:

```bash
python plot_scripts/theory_fig2/plot_overlaps.py /path/to/fig2_run --fork-steps 10
python plot_scripts/theory_fig2/plot_overlaps.py /path/to/fig2_run --fork-steps 10 --per-pair
python plot_scripts/theory_fig2/plot_overlaps.py /path/to/fig2_run --fork-steps 10 --rules nwta variable_target
python plot_scripts/theory_fig2/plot_overlaps.py /path/to/fig2_run --fork-steps 20 --max-points 100 --point-size 2 --no-error-bars
```

The latest completed analysis is selected by default. `--analysis` accepts a
specific completed analysis directory inside the run. With an analysis present,
`--fork-steps` is required and must name one saved length; errors list available
lengths. Training-only runs produce trajectories without this option:

```bash
python plot_scripts/theory_fig2/plot_overlaps.py /path/to/training_only_run
```

## What the plots show

Figure 2A has one panel per pair, shared y limits, and time `s=t/ns`. Rule colors
match Figure 1. Thin lines show individual training trajectories, thick lines
show their means, and shading shows ±1 sample SD. `--no-std-band` hides shading.

Figure 2B has one panel per rule with common x/y limits and a black identity
line. X is the Gaussian R7 rate at the actual starting weights; Y is the mean
rate measured from independent forks of those weights. Color identifies the
frozen starting stage, marker identifies the pair, and a shared legend gives
actual training-step counts. Faint points show individual training states;
bold points show averages over training states at the same stage/pair.
Both use ±1 SE bars: Gaussian integration horizontally and forks vertically.
Stage colors stay consistent across rules, filters, architectures and pair plots.
`--per-pair` adds one pair-panel figure per rule with the same colors and limits.

## Display controls and output

| Option | Effect |
| --- | --- |
| `--rules NAME ...` / `--exclude-rules NAME ...` | Mutually exclusive rule filters; default shows every saved rule. |
| `--max-points N` | Cap individual-state points per rule/architecture/selected length; summaries retain all training replicates. |
| `--sample-seed N` | Reproducible identity-based point sampling; default 0. The rule and pair panels use the same selected points. |
| `--point-size N` | Individual-state marker size; default 2. |
| `--no-error-bars` | Hide horizontal and vertical SE bars. |
| `--no-std-band` | Hide trajectory SD shading. |
| `--output PATH` | Save to an alternate figure directory. |

Other fork lengths are filtered out before axis limits and display sampling are
computed. Display options do not alter saved estimates or summaries.
PDF/PNG figures and `plot_options.json` go under the selected analysis's
`figures/` directory, or the run's `figures/` for training-only results.
Filenames are `trajectories_nd<N>`, `r7_nd<N>_steps<L>`, and, with `--per-pair`,
`r7_by_pair_nd<N>_<rule>_steps<L>`. The options file records the selected fork
length and stage-color mapping.
