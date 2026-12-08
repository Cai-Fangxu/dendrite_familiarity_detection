# Tests

Run the automated Python tests from the repository root:

```bash
JAX_PLATFORMS=cpu python -B -m unittest discover -s tests -v
```

Run an individual suite with `python -B -m unittest tests.test_variable_slope -v`, `python -B -m unittest tests.test_plan_grid_search -v`, or `python -B -m unittest tests.test_initialize_grid_search -v`. The driver tests require JAX, Flax, and NumPy; the grid-search tests require NumPy. Tests use small synthetic simulations and temporary files rather than production experiment data.

The root `test*.ipynb` files are historical exploratory notebooks, not automated tests; they remain in place to preserve their existing paths and workflow.

Figure 2 checks run with `JAX_PLATFORMS=cpu python -B -m unittest tests.test_theory_fig2 -v`.
These require Matplotlib as well as NumPy, SciPy, and JAX, and cover shared random
initialization, pair selection, frozen starting checkpoints, the selected-pair R7
integral and uncertainty, independent sequential forks and their SEs, fork-cache reuse,
and PDF/PNG plotting using a tiny temporary experiment.

The reorganized theory-check modules are under `theory_check/fig1/`,
`theory_check/fig2/`, and `theory_check/common/`. Run their focused suites with:

```bash
JAX_PLATFORMS=cpu python -B -m unittest tests.test_theory_fig1 tests.test_theory_fig1_decay tests.test_theory_fig1_plotting tests.test_fill_fig1_config tests.test_theory_fig2 -v
```
