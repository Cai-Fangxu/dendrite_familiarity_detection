"""Figure 3g analogue: four n panels comparing the available SNR learning rules."""

from common import best_capacity_by_nd, model_path, parser_for, read_summary, save_figure, trial_sd
from plot_scripts.capacity_panels import make_figure

N_VALUES = [1, 3, 5, 10]
MODEL_SPECS = [
    ("variable", "C1", r"variable-$u_{\mathrm{target}}$"),
    ("nwta", "C2", "n-WTA"),
]
COEFF_SPECS = [
    ("infty", "-", r"$c=\infty$"),
    ("1", ":", r"$c=1$"),
]


def load_curves(data_root):
    """Load only SNR model/correlation combinations available in the curated data."""
    curves = []
    for model, color, model_label in MODEL_SPECS:
        for coeff, linestyle, coeff_label in COEFF_SPECS:
            df = read_summary(model_path(data_root, model, coeff))
            curves.append((f"{model_label}, {coeff_label}", color, linestyle,
                           df.rename(columns={"ndR": "panel_n"})))
    return curves


def main(argv=None):
    """Render four aligned panels with shared limits that include the SD bars."""
    parser = parser_for(__doc__, "fig3g.pdf")
    args = parser.parse_args(argv)
    try:
        curves = load_curves(args.data_root)
        upper = 0.0
        for *_, df in curves:
            for n in N_VALUES:
                subset = best_capacity_by_nd(df.rename(columns={"panel_n": "ndR"}), n)
                if subset.empty:
                    raise ValueError(f"No SNR data for n={n}")
                upper = max(upper, (subset["capacity"] + trial_sd(subset)).max())
        fig = make_figure(
            curves, N_VALUES, nrows=1, ncols=4,
            panel_y_limits={n: (0, max(1.0, 1.05 * upper)) for n in N_VALUES},
        )
        fig.supylabel("SNR capacity")
        save_figure(fig, args.output)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
