# Theory-check experiments

These experiments compare simulations at fixed learning parameters with numerical
Gaussian expectations evaluated at the actual weights. Start with the figure's
note for its protocol, equations, configuration, saved arrays, and plotting:

| Folder | Experiment |
| --- | --- |
| [fig1/](fig1/README.md) | Drift and diffusion of stored-memory overlaps, using independent or fully shared inputs; spherical and legacy decay updates. |
| [fig2/](fig2/README.md) | Concentration of individual weight-overlap trajectories and their conditional local drift; spherical updates with fully shared inputs. |
| [common/](common/) | Shared learning/update code, parameter validation, and random streams. |

Plotting remains in `plot_scripts/theory_fig1/` and `plot_scripts/theory_fig2/`.
Simulation uses NumPy, SciPy, and JAX; Figure 1's decay rules also use the Flax-based
classes in `lib/neurons.py`. Plotting uses NumPy and Matplotlib. The runners default
to `float64`; `dtype: "float32"` explicitly selects lower simulation precision.
Accumulated empirical moments and numerical Gaussian integrals use NumPy float64.

## Notation and input geometry

| Symbol | Meaning / configuration |
| --- | --- |
| $N_d,N_s$ | Dendrites and synapses per dendrite; `nd` and derived `ns`. |
| $W_t$ | Weight matrix with dendrites as rows, shape $(N_d,N_s)$, after $t$ updates. |
| $n$ | Nominal selection count; integer for n-WTA, otherwise $0<n\le N_d$. |
| $u_r=\mathbf w_r\cdot\mathbf x_r$ | Activation for a **new** input. |
| $m_r=\mathbf w_r\cdot\mathbf x_r^{\rm old}$ | Overlap with an acquired memory (Figure 1). |
| $Q$ | Physical weight Gram matrix and covariance of new Gaussian activations. |
| $\tau$ | Memory age in updates; age zero is immediately after acquisition. |
| $\ell$ | Updates per hypothetical fork (`fork_steps`). |
| $\xi=t_{\rm additional}/N_s$ | Additional-learning time for memory diffusion. |
| $s=t/N_s$ | Rescaled ordinary-training time in Figure 2. The subscript in $Q_{rs}$ is instead a dendrite index. |

Each training step draws a fresh standard Gaussian pattern. For `independent`,
dendrites have disjoint axonal supports and independent local inputs, so physical
$Q=\operatorname{diag}(\|\mathbf w_r\|^2)$, or $I$ for unit weights. For `shared`,
all dendrites receive the same vector in the same coordinate order and $Q=WW^\top$.
A dot product between local arrays on disjoint supports is not a physical
cross-overlap.

Both runners enforce $N_dN_s=60{,}000$, with

$$
N_d\in\{1,2,3,4,5,10,12,15,20,30,50,60,75,100,150,300,400,750,1000,1500\}.
$$

Figure 2 additionally requires $N_d\ge2$. Rules may override `nd` and `n`.
The fallback values are `nd=100`, `n=10`; the supplied examples use `n=2`.
Required learning parameters must be finite and explicitly supplied for enabled
rules; `null` is not a parameter value. `enabled: false` skips that entry.

## Common spherical learning rules

[common/spherical.py](common/spherical.py) initializes Gaussian weights and
normalizes each row. With amplitude $a_r(\mathbf u)$, it applies

$$
\theta_r=\frac{a_r}{\sqrt{N_s}},\qquad
\mathbf v_r=\frac{\mathbf x_r-u_r\mathbf w_r}{\|\mathbf x_r-u_r\mathbf w_r\|},\qquad
\mathbf w'_r=\mathbf w_r\cos\theta_r+\mathbf v_r\sin\theta_r.
$$

Rows are renormalized for numerical stability. A tangent shorter than
$8\epsilon\|\mathbf x_r\|$ leaves the row unchanged. These are leading-angle
updates; the target specifies the amplitude, not an exact post-update activation.

Let $L=\Phi^{-1}(1-n/N_d)$ (derived from `n`, not a separate JSON parameter),
$T=b+\kappa$, and $M_r$ denote the selection mask.

| Rule | Amplitude $a_r$ and selection |
| --- | --- |
| `threshold` | $\mathbf1\{L<u_r<T\}(T-u_r)$. |
| `nwta` | $\mathbf1\{r\text{ is in the top }n\}\mathbf1\{u_r<T\}(T-u_r)$. |
| `variable_target` | Select $u_r>L$; if none pass, select the largest activation. With selected count $k\ge1$, use $M_r(b+n\kappa/k-u_r)$. This amplitude is signed. |
| `softmax_int` | $\eta e^{\beta_{\rm select}u_r}/\sum_j e^{\beta_{\rm select}u_j}$. |
| `softmax_nonint` | $(\eta/N_d)e^{\beta_{\rm select}u_r-\beta_{\rm select}^2/2}$. |

The first three require `b` and `kappa`, with $\kappa\ge0$; softmax requires
`eta > 0` and `beta_select >= 0`. For $n=N_d$, $L=-\infty$.
Spherical n-WTA breaks activation ties in favor of the larger index; the fallback
winner in variable-target learning uses the first maximum.
Figure 1's `*_decay` variants and their separate theoretical reference are
specified in its [experiment note](fig1/README.md#legacy-weight-decay-rules).

## Randomness and theoretical scope

Initialization, ordinary training, forks, and Gaussian integration use separate
streams. Indexed JAX keys preserve input identities across computational batch
and chunk boundaries. Compatible rules use paired initialization/training/fork
streams; numerical theory also identifies the rule. Figure 1 seeds change both
initialization and training; Figure 2 uses one fixed initialization per
architecture and varies only training sequences across its `seeds`.

The R4/R5/R7/R8 labels refer to the angular-plasticity results in the project's
[theory results](../notes/tmp/angular_plasticity_theory_results.pdf) and
[proofs](../notes/tmp/angular_plasticity_theory_proofs.pdf). The implemented
comparison equations are written in full in the figure notes. They are leading
large-$N_s$ predictions at fixed $N_d$ and fixed learning parameters. Shared-input
$Q$ can be singular when $N_d>N_s$; calculations use the realized weights/Gram
matrix. Finite-size effects and the finite duration of a fork can both affect
agreement. Sampling error bars quantify Monte Carlo uncertainty at the saved
state, not either approximation error.
