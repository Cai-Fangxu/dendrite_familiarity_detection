"""Figure 4h analogue: maximize SNR capacity over Nd at each noise level."""

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from common import (
    NOISE_DIR, N_VALUES, STYLE, THRESHOLD, finish_axes, noise_path,
    parser_for, read_summary, save_figure, trial_sd,
)


def load_noise_scan(data_root):
    """Load the zero-noise baseline and all curated noise levels at threshold 2.576."""
    root = data_root / NOISE_DIR / "coeff_infty"
    paths = sorted(root.glob(f"noise_*/threshold_{THRESHOLD}/max_points_df.csv"))
    if not paths:
        raise ValueError(f"No dendritic-noise SNR summaries in {root}")
    frames = [read_summary(noise_path(data_root, 0)).assign(noise=0.0)]
    for path in paths:
        noise = float(path.parents[1].name.removeprefix("noise_"))
        if not np.isfinite(noise) or noise < 0:
            raise ValueError(f"{path}: invalid noise level")
        if noise == 0:
            continue  # Use the same zero-noise baseline as fig4a.
        frames.append(read_summary(path).assign(noise=noise))
    return pd.concat(frames, ignore_index=True)


def best_capacity_by_noise(df, n):
    """Optimize over Nd and grid parameters separately at each noise level."""
    subset = df[df["ndR"] == n]
    return (subset.sort_values(["capacity", "b", "nd"],
                               ascending=[False, False, True], kind="stable")
            .drop_duplicates("noise").sort_values("noise"))


def main(argv=None):
    """Save the maximum-capacity-versus-noise panel using the available data."""
    parser = parser_for(__doc__, "fig4h.pdf")
    args = parser.parse_args(argv)
    try:
        df = load_noise_scan(args.data_root)
        with plt.rc_context(STYLE):
            fig, ax = plt.subplots(figsize=(2.3, 1.9))
            for index, n in enumerate(N_VALUES):
                subset = best_capacity_by_noise(df, n)
                if len(subset) != df["noise"].nunique():
                    raise ValueError(f"Incomplete noise coverage for n={n}")
                ax.errorbar(subset["noise"], subset["capacity"],
                            yerr=trial_sd(subset), fmt="o-", label=str(n),
                            color=f"C{index}", linewidth=0.75, markersize=1,
                            capsize=1.5, capthick=0.6, elinewidth=0.6)
            ax.set(xlabel=r"Dendritic noise level $\sigma$",
                   ylabel="Maximum SNR capacity")
            ax.set_title("Dendritic noise", pad=2)
            finish_axes(ax)
            ax.legend(title=r"$n$", ncol=3, frameon=False, handlelength=1.2,
                      columnspacing=0.8, borderpad=0.2, labelspacing=0.25)
            save_figure(fig, args.output)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
