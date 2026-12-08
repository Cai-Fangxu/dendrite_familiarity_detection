# Figure 2 — Weight-overlap trajectories and local drift

Figure 2 asks two questions: how tightly individual $Q_{rs}$ trajectories
concentrate across independent training sequences from identical initial weights,
and whether their conditional local drift agrees with a Gaussian expectation
evaluated at the actual frozen starting weights.

This experiment uses fully shared standard Gaussian inputs and the five spherical
rule families in the [common note](../README.md). It requires $N_d\ge2$, at least
two distinct training seeds, and unit-norm weight updates. Decay rules are rejected.
[run.py](run.py) handles training/storage/analysis, [forks.py](forks.py) measures
independent continuations, and [statistics.py](statistics.py) evaluates the local
rate and summarizes training replicates.

## A. Concentration of individual trajectories

For each architecture, draw one Gaussian matrix and normalize its rows to obtain
$W_0$. `init_seed` controls this initialization. The **same exact matrix** starts
every training replicate and every enabled rule at that architecture.

Each seed in `seeds` controls a different independent sequence of training
patterns. The patterns are fully shared across dendrites within a step; matching
seeds pair training inputs across rules. These seeds do not change $W_0$.
For fixed pairs, record

$$
Q_{rs}^{(k)}(t)=\mathbf w_r^{(k)}(t)^\top\mathbf w_s^{(k)}(t).
$$

Pair identities are selected before training and stay fixed across rules and
replicates at that architecture. `pairs` can explicitly specify distinct unordered
zero-based pairs. Otherwise `pair_seed` and `nd` seed uniform sampling without
replacement from all $r<s$, up to `sampling.num_pairs` (default six). All pairs
are used when fewer are available. The selection does not depend on trajectories
or measured/theoretical drift. Explicit reversed pairs are normalized; duplicates,
self-pairs, or indices invalid for any enabled rule are rejected.

The recording grid is the union of zero, every `record_every` updates through
`training_steps`, the final training step, and all frozen `stages`. At each
recording time save the selected pair overlaps. At each frozen stage also save
the full weights for experiment B. Initial pair overlaps must match exactly across
replicates; the plot loader verifies this against the saved initialization.

For $R$ ordinary-training replicates, the trajectory summary is

$$
\overline Q_{rs}(t)=\frac1R\sum_{k=1}^RQ_{rs}^{(k)}(t),\qquad
S_{rs}(t)=\sqrt{\frac1{R-1}\sum_{k=1}^R
\left(Q_{rs}^{(k)}(t)-\overline Q_{rs}(t)\right)^2}.
$$

The plot has one panel per pair, common y limits, and time $s=t/N_s$ on the x-axis.
All enabled rules share each pair's axes, using the same rule colors as Figure 1.
Thin paths show individual replicates, thick paths their means, and optional
shading $\pm1$ sample SD. A small $S_{rs}$ relative to the trajectory's change
supports approximate determinism at that architecture. The theoretical limit is
large $N_s$ at fixed $N_d$; finite networks need not have identical paths, and one
architecture alone does not establish a finite-size scaling law.

## B. Conditional drift from frozen-state forks

At each saved $W_t^{(k)}$, for each configured fork length $\ell$, start $K$
independent continuations from **that same** matrix. A fork evolves sequentially
for $\ell$ updates; each new fork resets to the original weights. All pairs use
the same full-network continuation. The hypothetical paths do not change
experiment A and may extend beyond its ordinary training horizon.

For pair $(r,s)$ and fork $j$, define

$$
Y_{rs}^{(k,j)}(t;\ell)=\frac{N_s}{\ell}
\left[Q_{rs}^{(k,j)}(t+\ell)-Q_{rs}^{(k)}(t)\right].
$$

The measured conditional rate and its SE are

$$
\boxed{\widehat G_{rs}^{(k)}(t;\ell)=\frac1K\sum_{j=1}^KY_{rs}^{(k,j)},\qquad
\operatorname{SE}_{\rm fork}=\frac{\operatorname{SD}_{j}(Y_{rs}^{(k,j)})}{\sqrt K}.}
$$

The SD uses denominator $K-1$ and is calculated from streamed centered moments.
`fork_batch_size` limits memory; it does not determine the independent sample
count. Fork keys include `fork_seed`, architecture, training seed, stage, length,
and fork index. Compatible rules have paired streams; distinct lengths have
distinct streams, rather than sharing one longer fork's prefix.

### Starting-state Gaussian theory (R5/R7)

At the actual $Q=WW^\top$, draw independent $\mathbf u\sim\mathcal N(0,Q)$ and
use the configured angular amplitudes $a_r(\mathbf u)$. The R5 moments are

$$
C_{rs}(Q)=\mathbb E[a_ra_s],\qquad F_{rs}(Q)=\mathbb E[a_ru_s].
$$

R7 predicts the rate in rescaled training time $s=t/N_s$:

$$
\boxed{\begin{aligned}
G_{rs}(Q)=\frac{dQ_{rs}}{ds}
={}&C_{rs}+F_{rs}+F_{sr}\\
&-Q_{rs}\left[F_{rr}+F_{ss}+\frac{C_{rr}+C_{ss}}2\right],\qquad r\ne s.
\end{aligned}}
$$

Only seven moments per selected pair are evaluated, in saved order
`C_rs, C_rr, C_ss, F_rs, F_sr, F_rr, F_ss`.
The integral uses fresh Gaussian draws, separate from training and fork inputs.
For $N_d<N_s$, a reduced QR decomposition $W^\top=UR$ gives factor $B=R^\top$;
otherwise $B=W$. Sampling $\mathbf u=B\mathbf z$, with standard Gaussian
$\mathbf z$, preserves $BB^\top=WW^\top$, including singular Gram matrices,
without an eigenvalue cutoff or pseudoinverse.

For $M$ Gaussian draws, theory SE is the sample SD of the **combined integrand**

$$
g_{rs}(\mathbf u)=a_ra_s+a_ru_s+a_su_r
-Q_{rs}\left[a_ru_r+a_su_s+\frac{a_r^2+a_s^2}{2}\right]
$$

divided by $\sqrt M$ (sample variance denominator $M-1$). This retains covariance
between all seven terms. The Gaussian batch size is a memory control.
Theory seeds identify `theory_seed`, rule, architecture, training seed and stage.
One starting-state prediction is reused for all fork lengths at that state.

Each comparison uses $G_{rs}(Q_t^{(k)})$ at the fork's starting weights. For
$\ell=1$, remaining differences can include finite-$N_s$ effects. Longer forks
measure a duration-averaged change and can have finite-duration bias relative to
the starting-state local rate. Increasing fork count reduces sampling error,
not this bias. Comparing saved lengths makes that dependence visible.

### Summaries and uncertainty across training states

At each fixed rule/architecture/stage/pair/length, average the $R$ conditional
measurements and the $R$ separately evaluated predictions. For either quantity,

$$
\bar z=\frac1R\sum_kz_k,\qquad
\operatorname{SE}_{\rm conditional}(\bar z)=\frac{\sqrt{\sum_k\operatorname{SE}_k^2}}R,
\qquad
\operatorname{SE}_{\rm between}=\frac{\operatorname{SD}_k(z_k)}{\sqrt R}.
$$

The first SE propagates independent fork or Gaussian integration error conditional
on the saved states. The second describes variation among the state estimates,
including their measurement noise; it is saved separately. Stages, pairs and fork
lengths are not additional training replicates. Predictions are averaged after
integration at each state, so the summary is $\overline{G(Q^{(k)})}$, not
$G(\overline Q)$. Shared pair paths and reused predictions also make points within
a state dependent.

The comparison plot uses one panel per rule and one selected fork length, common
x/y limits, and a black identity line. X is the starting-state prediction and Y
the conditional fork mean. Stage determines color and pair determines marker.
Faint points identify individual training states; bold points show their
stage/pair averages. Both use $\pm1$ SE bars (horizontal: Gaussian integration;
vertical: forks). These bars differ from Figure 1's approximate 95% intervals.

## Configuration and execution

```bash
python theory_check/fig2/run.py --config theory_check/fig2/config.example.json --validate-only
python theory_check/fig2/run.py --config theory_check/fig2/config.example.json
python plot_scripts/theory_fig2/plot_overlaps.py /path/to/fig2_run --fork-steps 10
```

The default phase runs training and analysis. To inspect trajectories first:

```bash
python theory_check/fig2/run.py --config theory_check/fig2/config.example.json --phase train
python plot_scripts/theory_fig2/plot_overlaps.py /path/to/fig2_run
python theory_check/fig2/run.py --run /path/to/fig2_run
python plot_scripts/theory_fig2/plot_overlaps.py /path/to/fig2_run --fork-steps 10
```

Commands are shown from the repository root. Direct script paths also resolve
imports correctly from other working directories. New runs use
`output_root/fig2_<UTC timestamp>`, where the default root is
`/media/fangxu/T7/dendritic_computation/theory_fig2`. `--output` selects another
new run directory; it and `--phase train` apply only to `--config` runs.
`--validate-only` creates no output.

| Setting | Runner fallback | Checked-in `config.example.json` |
| --- | --- | --- |
| `condition`, `dtype` | `shared`, `float64` | Same. |
| `nd`, `n` | 100, 10 | 100, 2 ($N_s=600$). |
| `init_seed`, `pair_seed` | 0, 1 | Same. |
| `seeds` | Integers 0–19 | Same; 20 independent training sequences. |
| `training_steps`, `record_every` | 6,000; 10 | 10,000; 10. |
| `stages` | `[0,50,100,200,500,1000,2000,4000,6000]` | Same. |
| `pairs`, `sampling.num_pairs` | Random pairs; six | Same. |
| `sampling.forks`, `fork_steps` | 50,000; `[1,10,20]` | 70,000; `[1,10,20,40]`. |
| `sampling.fork_batch_size`, `fork_seed` | 32; 2718 | Same. |
| `sampling.theory_samples`, `theory_batch_size`, `theory_seed` | 100,000; 4,096; 1729 | Same. |
| `sampling.train_chunk_steps` | 256 | Same. |

The example enables threshold, n-WTA and variable target, all with
$(b,\kappa)=(2.6,2.15)$. Both softmax entries are disabled. Rule-specific `nd` and
`n` overrides and required learning parameters follow the common validator.
Training stages must be unique nonnegative integers within `training_steps` and
are sorted during resolution; fork lengths are unique positive integers and
also sorted. At least two forks and two Gaussian samples are required. Fork
counts apply separately to every rule, seed, stage and length.

### Reanalyzing saved weights and reusing forks

```bash
python theory_check/fig2/run.py --run /path/to/fig2_run --theory-samples 200000
python theory_check/fig2/run.py --run /path/to/fig2_run --forks 100000 --fork-steps 1 10 20
```

A complete training run can be analyzed repeatedly. Each analysis gets a new
`analysis_<UTC timestamp>` directory with its own sampling settings and
provenance. Saved configuration is revalidated; ordinary weights are reused.
`--theory-seed` and `--fork-seed` select the respective stream roots.

Completed fork measurements are atomically cached per state and length. The
cache directory identity uses version 1, fork count and fork seed; its path
within the run also identifies rule, architecture, training seed, stage and
length. Changing Gaussian sample count/seed reuses matching forks. Adding a
length computes only that new length; changing fork count/seed computes a new
cache. Batch size is not part of the cache identity because indexed streams
preserve the samples. Changing counts with unchanged seeds reuses stream prefixes,
so these analyses are not independent experiments. New frozen stages require
new saved training checkpoints; analysis requires completed ordinary training.

## Recorded data

| Path under the run | Recorded contents |
| --- | --- |
| `config.json` | Resolved parameters, dtype, geometry, seeds, schedules and sampling. |
| `protocol.json` | Schema version 2, input/initialization/measurement definitions, pair-index convention and trajectory spread definition. |
| `environment.json` | Python/NumPy/JAX versions, devices, Git revision/status and UTC start. |
| `initialization_nd<N>.npz` | `weights` $(N_d,N_s)$, `pairs` $(J,2)$ and `initial_overlaps` $(J,)$. One file per architecture. |
| `schedule.npz` | `times` for trajectory recording and `stages` for frozen weights. |
| `training/<rule>_nd<N>/seed<S>/trajectory.npz` | `times`, `overlaps` $(T,J)$. |
| `training/<rule>_nd<N>/seed<S>/checkpoints.npz` | `times` for frozen stages, `weights` $(S,N_d,N_s)$ and `final_weights` $(N_d,N_s)$. |
| `training/<rule>_nd<N>/summary.npz` | `times`, trajectory `mean` and sample `std` $(T,J)$, and replicate `count`. |
| `fork_measurements/<hash>/metadata.json` | Cache identity, creation batch size and rate definition. |
| `fork_measurements/<hash>/<rule>_nd<N>/seed<S>/t<T>_steps<L>.npz` | Per-pair `mean`, `se`, individual-fork rate `std`, `initial_overlaps`, `pairs`, `stage`, `fork_steps` and `forks`. |
| `analysis_<timestamp>/metadata.json` | Actual analysis sampling settings, environment/provenance, reference and uncertainty descriptions. |
| `analysis_<timestamp>/<rule>_nd<N>/seed<S>.npz` | `stages`, `fork_steps`, `forks`, `pairs`; `initial_overlaps`, R7 `rate` and `se` $(S,J)$; `moments` $(S,J,7)$ and `moment_names`; `empirical`, `empirical_se`, `predicted`, `predicted_se` $(L,S,J)$. Theory is broadcast across lengths. |
| `analysis_<timestamp>/points.csv` | Rule, `nd`, `ns`, seed, `r,s`, stage, fork length/count, starting overlap, empirical rate/SE and theory rate/MC SE. |
| `analysis_<timestamp>/summary.csv` | Rule/geometry, `r,s`, stage, fork length/count, replicate count; `empirical_mean`, `theory_mean`, propagated `empirical_se`, `theory_mc_se`, and separate `empirical_between_replicate_se`, `theory_between_replicate_se`. |
| `analysis_<timestamp>/fork_cache.json` | Relative path to the fork cache used. |

In shapes, $T$ is trajectory-recording count, $S$ frozen-stage count, $J$ pair
count, and $L$ fork-length count; the `<S>` in `seed<S>` instead identifies a
seed. Every training replicate has a `complete.json`; `training_complete.json`
marks completion of all training. Each analysis has its own `complete.json`.
Cache entries are completed by atomic replacement. Plotting reads completed
training and completed analyses. Initial and frozen weights and final training
weights are retained; full fork paths and endpoint weights are discarded.

## Plotting

The [plotting guide](../../plot_scripts/theory_fig2/README.md) lists display
controls and examples. It reads the latest complete analysis, or the one supplied
with `--analysis`. With analysis available, `--fork-steps` must select exactly one
saved length. A training-only run produces trajectories without that option.

Outputs are `trajectories_nd<N>.pdf/.png`, `r7_nd<N>_steps<L>.pdf/.png`, and optional
`r7_by_pair_nd<N>_<rule>_steps<L>.pdf/.png`. They go under the selected analysis's
`figures/` directory (the run's `figures/` for training-only output), or `--output`.
`plot_options.json` records display settings, selected length and stage colors.
Display filtering/subsampling leaves estimates and summary statistics unchanged.
