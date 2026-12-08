"""Shared data selection and styling for the SNR-capacity figure panels."""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from scipy.interpolate import UnivariateSpline

ROOT_DIR = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))

from plot_scripts.capacity_panels import (
    best_capacity_by_nd as select_best_capacity,
    load_summary,
    save_figure,
)

THRESHOLD = 2.576
N_VALUES = [1, 2, 3, 4, 5, 10]
MODEL_DIRS = {
    "nwta": "gridSearch_nWTA_snr_metric",
    "variable": "gridSearch_int_variable_n_min1_snr_metric",
}
NOISE_DIR = "gridSearch_DendriticNoise_nWTA_snr_metric"
STYLE = {
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "lines.linewidth": 1.0, "axes.linewidth": 0.8,
    "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "xtick.minor.width": 0.6, "ytick.minor.width": 0.6,
}


def model_path(data_root, model="nwta", coeff="infty"):
    """Resolve a model's fixed-threshold SNR summary."""
    base = Path(data_root) / MODEL_DIRS[model] / f"coeff_{coeff}"
    return base / f"threshold_{THRESHOLD}" / "max_points_df.csv"


def noise_path(data_root, noise):
    """Resolve independent-input n-WTA data at a dendritic noise level."""
    if not np.isfinite(noise) or noise < 0:
        raise ValueError("Noise must be finite and nonnegative")
    if noise == 0:
        return model_path(data_root)
    return (Path(data_root) / NOISE_DIR / "coeff_infty" / f"noise_{noise:g}"
            / f"threshold_{THRESHOLD}" / "max_points_df.csv")


def read_summary(path):
    """Load an SNR summary and require the shared 60,000-synapse budget."""
    df = load_summary(path, "ndR")
    if "ns" not in df:
        raise ValueError(f"{path}: ns is required to verify the synapse budget")
    ns = pd.to_numeric(df["ns"], errors="raise")
    if not np.isfinite(ns).all() or not np.allclose(df["nd"] * ns, 60000):
        raise ValueError(f"{path}: expected 60,000 total synapses in every row")
    if (df["ndR"] <= 0).any() or (df["ndR"] > df["nd"]).any():
        raise ValueError(f"{path}: ndR must be positive and no larger than nd")
    if "n_samples" in df and (df["n_samples"] % 1 != 0).any():
        raise ValueError(f"{path}: n_samples must be an integer")
    df["ns"] = ns
    print(f"Loaded {path}")
    return df


def best_capacity_by_nd(df, n):
    """Select one SNR optimum per dendrite count, with largest-b tie breaking."""
    return select_best_capacity(df.rename(columns={"ndR": "panel_n"}), n)


def trial_sd(df):
    """Recover trial SD from SEM; legacy summaries without counts assume six."""
    return df["sem"] * np.sqrt(df["n_samples"] if "n_samples" in df else 6)


def parser_for(description, filename):
    """Build common CLI options with paths independent of the working directory."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data-root", type=Path, default=ROOT_DIR / "data",
                        help="Curated data directory (default: repository data/)")
    parser.add_argument("--output", type=Path, default=SCRIPT_DIR / filename)
    return parser


def finish_axes(ax):
    """Apply the compact panel style with a nonnegative capacity axis."""
    ax.set_ylim(bottom=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="both", which="major", length=3)
    ax.tick_params(axis="both", which="minor", length=2)


def draw_capacity_curve(ax, subset, color, label):
    """Draw measured SD bars and the reference's spline in log dendrite count."""
    x = subset["nd"].to_numpy()
    y = subset["capacity"].to_numpy()
    positive = y > 0
    if positive.sum() >= 4:
        # As in fig4, SEM weights the descriptive spline; bars show trial SD.
        spline = UnivariateSpline(
            np.log(x[positive]), y[positive],
            w=1 / np.maximum(subset["sem"].to_numpy()[positive], 1e-10),
            k=3, s=int(positive.sum()),
        )
        x_plot = np.geomspace(x[positive].min(), x[positive].max(), 300)
        ax.plot(x_plot, spline(np.log(x_plot)), color=color,
                label=label, linewidth=0.75)
    else:
        ax.plot(x, y, color=color, label=label, linewidth=0.75)
    ax.errorbar(x, y, yerr=trial_sd(subset), fmt="o", markersize=1,
                capsize=1.5, capthick=0.6, elinewidth=0.6, color=color)


def plot_capacity_panel(df, title, output, show_legend=True):
    """Plot SNR capacity versus dendrite count for the six available n values."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(2.3, 1.9))
        for index, n in enumerate(N_VALUES):
            subset = best_capacity_by_nd(df, n)
            if subset.empty:
                raise ValueError(f"No SNR data for n={n}")
            draw_capacity_curve(ax, subset, f"C{index}", str(n))
        ax.set(xscale="log", xlabel=r"$N_d$", ylabel="SNR capacity")
        ax.set_title(title, pad=2)
        finish_axes(ax)
        if show_legend:
            legend = ax.legend(title=r"$n$", ncol=3, frameon=False,
                               handlelength=1.2, columnspacing=0.8,
                               borderpad=0.2, labelspacing=0.25)
            legend.get_title().set_fontsize(8)
        save_figure(fig, output)


def capacity_main(noise, filename, title, argv=None):
    """Run the noise-free or fixed-noise capacity-versus-dendrites CLI."""
    parser = parser_for(__doc__, filename)
    parser.add_argument("--noise", type=float, default=noise,
                        help="Dendritic noise level; zero selects the baseline")
    args = parser.parse_args(argv)
    try:
        df = read_summary(noise_path(args.data_root, args.noise))
        panel_title = title if args.noise == noise else f"Dendritic noise ({args.noise:g})"
        plot_capacity_panel(df, panel_title, args.output, show_legend=args.noise == 0)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"error: {exc}\n")
