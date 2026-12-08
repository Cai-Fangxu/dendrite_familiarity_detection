# Figure 1 — Stored-memory drift and diffusion

The experiment measures how a real acquired memory's dendritic overlaps change
under further learning, conditional on an actual trained weight state. Independent
forks from that state estimate drift and diffusion; independent Gaussian
integration supplies the local theoretical comparison.

[Shared notation and spherical rules](../README.md) define the geometry and
amplitudes. [run.py](run.py) trains and measures, [statistics.py](statistics.py)
computes empirical/theoretical moments, and [fill_config.py](fill_config.py)
optionally prepares learning parameters from existing capacity summaries.

## Training, memory selection, and forks

An invocation runs one `condition`: `independent` or `shared`. For each enabled
rule and seed, initialize weights and train sequentially through the increasing
`stages`. Matching seeds pair random streams across compatible rules.

At stage $t$, select the configured ages $\tau<t$. A selected pattern was learned
on update $t-\tau$, with zero-based input-stream index $t-\tau-1$. Thus $\tau=0$
is the most recently learned pattern. The runner regenerates the exact acquisition
pattern from its indexed training key and records the full overlap vector
$\mathbf m(t;\tau)$. Ages $\tau\ge t$ are reported and omitted for that stage;
a stage with no available ages produces no snapshot. Later measured stages still
include all intervening training updates.

At each frozen $W_t$, generate $K$ independent hypothetical sequences of length
$\ell$. Every sequence starts at $W_t$ and evolves sequentially within its fork.
All selected old patterns use the same fork paths, preserving their dependence.
These continuations do not modify ordinary training. Full fork paths and endpoint
weights are discarded after accumulating overlap increments.

For pattern $p$ and fork $j$, define

$$
\Delta m_{pr}^{(j)}=m_{pr}^{\prime(j)}-m_{pr},\qquad
\overline{\Delta m}_{pr}=\frac1K\sum_{j=1}^K\Delta m_{pr}^{(j)},
$$

$$
\widehat\Sigma_{p,rs}=\frac1{K-1}\sum_{j=1}^K
(\Delta m_{pr}^{(j)}-\overline{\Delta m}_{pr})
(\Delta m_{ps}^{(j)}-\overline{\Delta m}_{ps}).
$$

The measured coefficients in time $\xi=t_{\rm additional}/N_s$ are

$$
\boxed{\widehat A_{pr}=\frac{N_s}{\ell}\overline{\Delta m}_{pr},\qquad
\widehat D_{p,rs}=\frac{N_s}{\ell}\widehat\Sigma_{p,rs}.}
$$

Both coefficients scale by $N_s/\ell$; the covariance is centered. A point
identifies a rule, seed, stage, age, and dendrite (or pair). The covariance is
computed separately for each old pattern across forks, not across old patterns
or training states. Full dendrite-by-dendrite covariance is saved for every age.

## Independent-input spherical reference (R4)

For $\mathbf z\sim\mathcal N(0,I_{N_d})$, exchangeability gives

$$
D^{\rm G}=\mathbb E[a_r(\mathbf z)^2],\qquad
\boxed{A_{pr}^{\rm th}=-\tfrac12D^{\rm G}m_{pr},\quad
D_{rr}^{\rm th}=D^{\rm G},\quad D_{r\ne s}^{\rm th}=0.}
$$

The numerical integral pools $a_r^2$ over dendrites within each Gaussian sample.
It does not count those dendrites as independent samples. One integral per rule
is reused across all seeds and snapshots in a run; its numerical uncertainty is
therefore shared. Stored `C` is $D^{\rm G}I$, `H` is $-C/2$, and `F` is a zero
placeholder in this case, rather than an estimate of the unused full moment.
Drift predictions and their group estimates are recomputed for each memory's
full overlap vector. Only the explicit factor $m_{pr}$ depends on memory age or
training stage in this reference.

## Shared-input spherical reference (R8)

Use the actual $Q_t=W_tW_t^\top$ at each snapshot. Independent Gaussian draws
$\mathbf u\sim\mathcal N(0,Q_t)$ give

$$
C_{rs}=\mathbb E[a_ra_s],\qquad F_{rs}=\mathbb E[a_ru_s],\qquad J=FQ_t^+,
$$

$$
H=J-\operatorname{diag}\bigl(F_{rr}+\tfrac12C_{rr}\bigr),\qquad
\boxed{\mathbf A_p^{\rm th}=H\mathbf m_p,\qquad \mathbf D^{\rm th}=C.}
$$

The same $C,F,H$ serve every memory at one snapshot, but $H\mathbf m_p$ uses
that memory's entire vector. In stored arrays memories are rows, so `A = m @ H.T`.
Each seed/stage has its own integration; neither time-averaged $Q$ nor an average
pairwise correlation is substituted. Cross-diffusion concerns two dendrites'
overlaps with the **same** stored pattern.

`gram_factor` symmetrizes $Q$ and retains eigenvalues above
$N_d\epsilon\max(\lambda_{\max},1)$. Its sampling factor and pseudoinverse use
the same retained subspace; a substantially negative eigenvalue raises an error.
Saved `rank` is this numerical rank. This supports singular realized Gram
matrices without an identity substitution or ridge term.

For the point table, `choose_pairs` orders all unordered off-diagonal pairs by
predicted $C_{rs}$ and selects up to `max_pairs` evenly spaced ranks, including
both extremes when at least two pairs are selected. Selection is performed per
snapshot using theory, never measured agreement. Pair identities can change
between snapshots. Negative predicted values can occur for signed amplitudes.
`max_pairs: 0` suppresses cross rows; full covariance matrices are still saved.

## Legacy weight-decay rules

`threshold_decay`, `nwta_decay`, and `variable_target_decay` call respectively
`Neuron_Decay_NonInt`, `Neuron_Decay_Int`, and
`Neuron_Decay_Int_Variable_n_min1` in [lib/neurons.py](../../lib/neurons.py).
They require their own `b`, `kappa`, and `beta_decay`. Initial Gaussian weights
are scaled by $1/\sqrt{N_s}$ without normalization; subsequent updates also
preserve the legacy norm dynamics.

With selection $M_r$, target $T_r$, and $\beta=\beta_{\rm decay}$, simulation uses

$$
\Delta\mathbf w_r=M_r\left[
\frac{\mathbf x_r}{\|\mathbf x_r\|^2}
\left(T_r-(1-\beta/N_s)u_r\right)-\frac{\beta}{N_s}\mathbf w_r\right].
$$

Masks and targets follow the corresponding families in the common note, including
upper-target gates and variable-target fallback. Legacy n-WTA gives lower indices
priority at ties. Decay acts on selected branches even when $T_r-u_r=0$.
`beta_decay` is distinct from softmax `beta_select`; validation accepts any finite
decay value, so the configured sign is part of the experiment.

The implemented leading-order reference uses

$$
a_r=M_r(T_r-u_r),\quad p_r=\mathbb E[M_r],\quad
C=\mathbb E[\mathbf a\mathbf a^\top],\quad F=\mathbb E[\mathbf a\mathbf u^\top].
$$

For shared inputs, $Q=WW^\top$ includes the actual squared norms, and

$$
H_{\rm decay}=FQ^+-\beta\operatorname{diag}(\mathbf p),\qquad
\mathbf A_p^{\rm th}=H_{\rm decay}\mathbf m_p,\qquad \mathbf D^{\rm th}=C.
$$

For independent inputs, sample $u_r\sim\mathcal N(0,q_{rr})$ independently and use

$$
A_{pr}^{\rm th}=\left(\frac{\mathbb E[a_ru_r]}{q_{rr}}-\beta p_r\right)m_{pr},\quad
D_{rr}^{\rm th}=\mathbb E[a_r^2],\quad D_{r\ne s}^{\rm th}=0.
$$

Here stored `C` and `F` contain only the relevant diagonals. At zero norm the
pseudoinverse defines the drift on realizable overlaps. All decay integrals are
recomputed at each snapshot, including independent inputs, to retain actual norm
differences. The exact simulation retains input-length and $\beta u_r/N_s$
corrections that are subleading in this reference. These are decay predictions,
not the spherical R4/R8 formulas.

## Uncertainty and interpretation

Drift SE is $(N_s/\ell)\sqrt{\widehat\Sigma_{p,rr}/K}$. Covariance uncertainty
uses independent, nearly equal fork groups. For group estimates $v_g$, counts
$K_g$, and $w_g=K_g/\sum_hK_h$, `batch_se` computes

$$
\bar v_w=\sum_gw_gv_g,\qquad
\operatorname{SE}_{\rm groups}(v)=
\sqrt{\frac{\sum_gw_g^2(v_g-\bar v_w)^2}{1-\sum_gw_g^2}}.
$$

It is applied componentwise to scaled group covariances and to Gaussian-integral
groups. The main empirical covariance comes from merged centered moments over
all $K$ forks, not from averaging group covariances. Gaussian groups propagate
uncertainty through $H$ and each full $\mathbf m_p$.

Diffusion age averages use the mean of age-resolved covariances. Their SE averages
ages **within each group first**, retaining dependence from shared fork paths.
This is not the covariance of an age-averaged overlap. The plotter uses approximate
conditional 95% intervals ($1.96$ SE); residual SE combines independent empirical
and theory SEs in quadrature. Points sharing a trained state, fork paths, or a
reused theory integral are dependent.

$\ell=1$ is the one-step local test. Longer forks measure finite-duration endpoint
moments compared with theory at the starting state. They can introduce bias as
weights evolve; increasing $K$ only reduces sampling error. For slowly varying
coefficients and roughly Gaussian increments,

$$
\operatorname{SE}(\widehat A_r)\approx\sqrt{\frac{N_sD}{K\ell}},\qquad
\frac{\operatorname{SE}(\widehat D_{rr})}{D}\approx\sqrt{\frac{2}{K-1}}.
$$

Counts are fixed, without adaptive stopping. Near-zero overlaps remain useful
for diffusion and residual comparisons; drift is not divided by overlap.
The leading large-$N_s$ reference can also have finite-size error, especially
when $N_d$ is comparable to or larger than $N_s$.

## Configuration and execution

Commands below are from the repository root. Direct script paths also work from
other working directories when given appropriate configuration paths.

```bash
python theory_check/fig1/run.py --config theory_check/fig1/config.example.json --validate-only
python theory_check/fig1/run.py --config theory_check/fig1/config.example.json
python theory_check/fig1/run.py --config theory_check/fig1/config.example_max_corr.json
python theory_check/fig1/run.py --config /path/to/config.json --fork-steps 20 --forks 50000
bash run_theory_fig1.sh --validate-only
```

`--output` names a new run directory that must not exist. Otherwise a timestamped
`fig1_<UTC timestamp>` directory is created under `output_root` (default
`/media/fangxu/T7/dendritic_computation`). The shell helper runs shared then
independent example configurations and forwards arguments to both; `PYTHON`
selects its interpreter. `--validate-only` checks settings without creating output.

| Setting | Runner fallback | Checked-in examples |
| --- | --- | --- |
| `condition` | Required | Independent / shared in the respective files. |
| `nd`, `n` | 100, 10 | 100, 2 ($N_s=600$). |
| `stages` | Independent: `[6000]`; shared: `[600,3000,12000]` | Independent: `[6000]`; shared: `[10,50,100,200,500,1000,2000,6000]`. |
| `ages` | `[0,10,100,300,500]` | Same for independent; shared adds age 5. |
| `seeds` | `[0,1,2]` | `[0,1,2]`. |
| `sampling.forks`, `fork_steps` | 50,000; 10 | 100,000; 40. |
| `sampling.fork_batch_size`, `uncertainty_groups` | 32; 20 | Same. |
| `sampling.theory_samples`, `theory_batch_size`, `theory_seed` | 100,000; 4,096; 1729 | Same. |
| `sampling.train_chunk_steps`, `max_pairs` | 256; 30 | Same. |

Stages must be positive, increasing and unique. Ages and seeds are nonnegative,
unique integer lists; ages are sorted on resolution. At least two uncertainty
groups and two samples per group are required for both forks and theory.
The fork count is per seed/snapshot, not divided among seeds or ages.

Both examples enable n-WTA, variable target, and their decay variants. Independent
parameters are n-WTA $(b,\kappa)=(2.6,2.15)$ and variable target $(3.2,2.05)$;
the corresponding decay coefficients are 8.648939 and 10.320639. Shared parameters
are n-WTA $(2.6,2.15)$ and variable target $(3.8,1.95)$, with decay coefficients
8.648939 and 12.937421. Other entries are disabled. These are fixed example
settings, not fallback learning parameters; the runner never selects parameters
from grid searches.

To explicitly prepare a configuration from existing capacity summaries, edit
`SOURCE_DIRS` in [fill_config.py](fill_config.py) and run:

```bash
python theory_check/fig1/fill_config.py --config /path/to/config.json --dry-run
python theory_check/fig1/fill_config.py --config /path/to/config.json
```

The helper searches mapped folders for `max_points_df.csv`, matches dimensions
and nominal `n`, and selects the highest finite-capacity row (ties retain the
first row in sorted file order). Relative source paths use the repository root;
`{nd}`, `{n}`, `{ns}` placeholders are supported. It translates `bk-b` to `kappa`
and legacy `beta` to `beta_decay`. Softmax rows without `n` need matching metadata
in `tmp_data/softmax_calibrations.json` or `--calibration-file`. A missing match or
incomplete winning row disables the rule and clears missing values; disabled
entries are untouched. Default output is `<config-stem>.filled.json`; `--output`
and `--in-place` override that destination.

## Recorded data

The run root has resolved `config.json`, `environment.json` (Python/NumPy/JAX,
devices, Git revision/status and UTC start), and a final `complete.json`.
Each measured state is stored in `<rule>_<condition>_seed<S>_t<T>/`:

| File | Recorded contents |
| --- | --- |
| `metadata.json` | Rule/parameters, geometry, condition, seed/stage, eligibility, update/reference identifiers, age convention, fork settings, pair-selection and uncertainty definitions; numerical rank, Gram diagnostics, norm extrema/mean and maximum deviation from unit norm. |
| `snapshot.npz` | `weights` $(N_d,N_s)$, `Q` $(N_d,N_d)$, `old_patterns`, `old_norms`, `weight_norms`, `overlaps` $(P,N_d)$, `ages`, one-based `acquisition_times`, zero-based `acquisition_indices`, and selected `pairs` $(J,2)$. |
| `empirical.npz` | `K`, unscaled `increment_mean` $(P,N_d)$, unscaled `increment_covariance` $(P,N_d,N_d)$, `group_counts`, `group_mean` $(G,P,N_d)$, `group_covariance` $(G,P,N_d,N_d)$, and `scale` $=N_s/\ell$. |
| `theory.npz` | `C`, `F`, `H`, `A`; `C_se`, `F_se`, `H_se`; Gaussian group `counts`, `batch_C` $(G,N_d,N_d)$, `batch_A` $(G,P,N_d)$; `rank`. Decay also saves `selection_probability` and its SE. |
| `points.csv` | Rule/parameters, update, geometry, seed, stage `t`, age/acquisition, dendrite indices `r,s`, overlap, fork count/length, `kind` (`drift`, `diagonal`, `cross`), `predicted`, `observed`, `empirical_se`, `theory_se`, `age_averaged`. |
| `complete.json` | Written after all snapshot files; plotting ignores incomplete snapshots. |

Here $P$ is the number of valid ages, $J$ the selected pair count, and $G$ the
uncertainty group count. Independent `old_patterns` have shape $(P,N_d,N_s)$ and
`old_norms` $(P,N_d)$; shared shapes are $(P,N_s)$ and $(P,)$. Theory drift SE is
recoverable from `batch_A` and `counts` and is present in the point table.
Age-averaged diffusion rows use `age=acquisition=-1` and `age_averaged=True`.
Requested but unavailable ages remain in the run configuration only.

Snapshot diagnostics include

$$
R=\frac1{N_d}\sum_{r,s}Q_{rs},\qquad
Q_{\rm off,rms}=\sqrt{\frac{\sum_{r\ne s}Q_{rs}^2}{N_d(N_d-1)}}.
$$

The off-diagonal diagnostic is zero for $N_d=1$. Decay diagnostics reflect both
norm and alignment changes. Frozen weights and selected acquired patterns are
retained; ordinary full weight histories and fork trajectories are not stored.

## Plots

```bash
python plot_scripts/theory_fig1/plot_coefficients.py /path/to/independent_run /path/to/shared_run
python plot_scripts/theory_fig1/plot_coefficients.py /path/to/run10 /path/to/run20 --rules nwta variable_target
python plot_scripts/theory_fig1/plot_coefficients.py /path/to/run --max-points 100 --point-size 2 --no-error-bars
```

| Output | Axes and comparison |
| --- | --- |
| `independent_AB` | A: observed overlap vs measured drift, with $-D^{\rm G}m/2$ lines. B: overlap vs diagonal diffusion, with $D^{\rm G}$ horizontal lines. Decay predictions use state-specific x markers in both panels. |
| `shared_CDE` | Predicted vs measured drift (C), diagonal diffusion (D), and cross-diffusion (E), with identity lines. D/E average ages within each snapshot. E also shows zero references. |
| `shared_CDE_by_stage` | The same C/D/E comparison with one row per stage, matching each column's limits to the combined figure. |
| `<condition>_residuals` | Age-resolved drift/diagonal/cross residuals vs age, overlap, and stage. |
| `gram_diagnostics` | Shared-input $R$, off-diagonal RMS and numerical rank vs stage, retaining all snapshots. |

Color identifies the rule; marker shape identifies stage; age adjusts opacity.
The spherical rule colors are blue `#0072B2`, vermilion `#D55E00`, green `#009E73`,
purple `#CC79A7`, and gold `#E69F00` in the common rule-table order. Decay uses
lighter blue/orange/green (`#56B4E9`, `#F3A366`, `#73C9A8`). No slopes are fitted.

All saved rules are shown by default. `--rules` and `--exclude-rules` are mutually
exclusive filters. `--max-points` caps displayed points per rule/stage/panel;
`--sample-seed` (default 0) controls reproducible identity-based sampling across
seeds/ages, independent of observed values and input-file order. Combined and
stage-row panels use the same selections. Marker size defaults to 3; error bars
are shown unless `--no-error-bars` is supplied. Display controls do not alter
saved estimates, age averaging, or numerical theory.

PDF/PNG outputs and `plot_options.json` go in the first run's
`figures/nd<N>_steps<L>/`, or beneath `--output`. Architectures and fork lengths
are separated. Different parameters across input conditions are accepted; conflicting
parameters for the same condition/architecture/rule and duplicate point identities
are rejected. At most 12 distinct stages can be displayed together.
