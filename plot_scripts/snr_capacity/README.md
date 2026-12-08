# SNR-capacity panels

These scripts reproduce the comparisons in Figure 4a, 4e, 4h, and the four-panel
Figure 3g script using the existing **SNR-capacity summaries at threshold 2.576**
and a total of 60,000 synapses. They do not run simulations or convert percentile
capacities. The original figure scripts are unchanged.

Run from the repository root (or use absolute script paths from any directory):

```bash
python plot_scripts/snr_capacity/fig4a.py
python plot_scripts/snr_capacity/fig4e.py
python plot_scripts/snr_capacity/fig4h.py
python plot_scripts/snr_capacity/fig3g.py
```

Dependencies: NumPy, pandas, SciPy, and Matplotlib. The local pyenv environment
`cpu` contains these; prefix commands with `PYENV_VERSION=cpu` if needed.
Use `MPLBACKEND=Agg` for headless rendering.

Each script writes its PDF beside itself. All accept `--output PATH`
(including a `.png` path for a raster preview) and `--data-root PATH`.
The latter must have the same subdirectory layout as the repository's `data/`.
The 4a/4e wrappers also accept `--noise VALUE`.

## Panels and inputs

| Script | Comparison | SNR input below data/ |
| --- | --- | --- |
| fig4a.py | Capacity versus Nd for n = 1, 2, 3, 4, 5, 10, independent inputs | gridSearch_nWTA_snr_metric/coeff_infty/threshold_2.576/ |
| fig4e.py | Same comparison at dendritic noise 0.3 | gridSearch_DendriticNoise_nWTA_snr_metric/coeff_infty/noise_0.3/threshold_2.576/ |
| fig4h.py | Maximum capacity over Nd versus dendritic noise, separately for each n | Baseline above plus all curated noise_*/threshold_2.576/ summaries |
| fig3g.py | Capacity versus Nd in four panels, n = 1, 3, 5, 10 | gridSearch_nWTA_snr_metric and gridSearch_int_variable_n_min1_snr_metric, coeff_infty and coeff_1 |

Each directory supplies `max_points_df.csv`. Input paths are printed during rendering.
All summaries use the corrected `threshold_2.576/` directory name.

The currently curated noise levels are 0, 0.1, 0.2, 0.3, 0.35, and 0.4. Working results
under `tmp_data/` are not automatically included. There are no curated SNR
summaries for the non-interacting rule or c=4, so Figure 3g includes only
variable-target and n-WTA at c=infinity and c=1. It never substitutes the old
percentile data for missing SNR curves.

## Selection and plotting conventions

- Select the greatest capacity at each (n, Nd); break capacity ties by greatest b.
  Figure 4h then selects the maximum across Nd at each (n, noise), retaining
  the selected row's uncertainty. Parameters and Nd may change with noise.
- Error bars show trial standard deviation, as in the originals:
  `sqrt(n_samples) * sem`. Some noise summaries contain 12 samples rather than
  six, so their actual count is used. A legacy summary without `n_samples`
  falls back to six.
- Figure 4a/e use the original SEM-weighted smoothing spline in log(Nd);
  measured points and SD bars remain visible. The spline is only a visual guide.
  Figure 3g and 4h connect measured optima directly.
- Capacity axes start at zero and expand to include the data; the original
  Figure 3 limit of 1800 would clip these SNR results. Figure 3g shares its
  capacity range across all four panels.
- Figure 3g preserves model colors (C1 variable-target, C2 n-WTA) and correlation
  line styles (solid for c=infinity, dotted for c=1). Figure 4 uses color for n.
  As in the original, 4e shares 4a's color key and omits the in-panel legend.

The metric is SNR(t) = (mean_familiar(t) - mean_unfamiliar) /
sqrt(var_familiar(t) + var_unfamiliar). As implemented in
[lib/utils.py](../../lib/utils.py), capacity averages the ages immediately before
downward threshold crossings. No crossing returns zero, including a trace that
stays above threshold throughout the recording. These plots consume those
precomputed capacities and cannot reassess recording-window censoring from
the summary tables.
