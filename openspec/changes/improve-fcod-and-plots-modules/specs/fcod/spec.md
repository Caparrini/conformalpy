## MODIFIED Requirements

### Requirement: Visualize FCODs
The system SHALL provide plotting functions for FCOD visualization organized as a package under `conformalpy.fcod` (implemented as `conformalpy/fcod/plots/` with thematic submodules), each function SHALL return a `(fig, ax)` tuple where `fig` is a `matplotlib.figure.Figure` and `ax` is either a single `matplotlib.axes.Axes` (for single-axes plots) or a `numpy.ndarray` of `Axes` (for grid layouts), and every function SHALL use the canonical outcome taxonomy (`SC`, `SI`, `TS0`, `TS1`, `MC`, `MU`, `Empty`) with colors and labels imported from `conformalpy.plots._outcomes_taxonomy`.

#### Scenario: Plot FCOD curves with confidence bands
- **WHEN** `plot_fcod(fcod_result, show_ci=True)` is called with an FCOD result produced by `compute_fcod_with_ci`
- **THEN** a `(fig, ax)` tuple is returned
- **AND** one line per outcome key is drawn with the canonical color from `OUTCOME_COLORS`
- **AND** a shaded confidence band is drawn for each outcome using the CI bounds in the result

#### Scenario: Plot FCOD with density overlay
- **WHEN** `plot_fcod(fcod_result, show_density=True, density_type="histogram", feature_values=values)` is called
- **THEN** a `(fig, ax)` tuple is returned
- **AND** the main axes contains FCOD curves
- **AND** a histogram of `feature_values` is drawn in an attached density axes accessible as `ax._density_ax`
- **AND** the density uses `DEFAULT_DENSITY_COLOR` and `DEFAULT_DENSITY_ALPHA` from `conformalpy.plots._density`

#### Scenario: Plot stacked FCOD as area chart
- **WHEN** `plot_stacked_fcod(fcod_result)` is called (default `kind="area"`)
- **THEN** a `(fig, ax)` tuple is returned
- **AND** the axes contains a stacked-area rendering of the outcome proportions summing to 1.0 at every grid point
- **AND** the legend labels are taken from `OUTCOME_LABELS` for the detected outcome keys

#### Scenario: Plot stacked FCOD as bar chart
- **WHEN** `plot_stacked_fcod(fcod_result, kind="bars")` is called
- **THEN** a `(fig, ax)` tuple is returned
- **AND** the axes contains a stacked-bar rendering (replacing the former `plot_stacked_bars_by_class`)

#### Scenario: Plot stacked FCOD split by class
- **WHEN** `plot_stacked_fcod(fcod_by_class={0: fcod0, 1: fcod1}, feature_values_by_class=values_by_class, class_names=["neg", "pos"])` is called
- **THEN** a `(fig, ax)` tuple is returned where `ax` is an array with one axes per class
- **AND** each column renders one class's stacked FCOD using the canonical colors
- **AND** density rows are aligned across columns with a shared x-axis range

#### Scenario: Plot model comparison for a single outcome
- **WHEN** `plot_model_comparison_fcod({"model_a": fcod_a, "model_b": fcod_b}, outcome="SC", show_ci=True)` is called with fcod results from `compute_fcod_with_ci`
- **THEN** a `(fig, ax)` tuple is returned
- **AND** one line per model is drawn for the requested outcome
- **AND** a shaded CI band per model is drawn when `show_ci=True`
- **AND** a `ValueError` is raised if the requested `outcome` key is not present in any of the supplied FCOD results

#### Scenario: Plot multi-feature FCOD grid
- **WHEN** `plot_multi_feature_fcod(fcod_results={"feat_a": fcod_a, "feat_b": fcod_b}, n_cols=2)` is called
- **THEN** a `(fig, ax)` tuple is returned where `ax` is a 2D numpy array shaped `(ceil(n_feats/n_cols), n_cols)`
- **AND** each populated axes renders the per-feature FCOD using `plot_fcod` internally
- **AND** unused grid cells are hidden via `ax_cell.set_visible(False)`

#### Scenario: Plot interaction FCOD as heatmap
- **WHEN** `plot_interaction_fcod(interaction_result, cmap="RdYlGn", vmin=0, vmax=1)` is called with output of `compute_interaction_fcod`
- **THEN** a `(fig, ax)` tuple is returned
- **AND** the axes contains a 2D heatmap of the requested outcome proportion
- **AND** a colorbar is attached with label `colorbar_label`
- **AND** axis ticks and labels derive from the `feature_name_x` and `feature_name_y` keys of the result

#### Scenario: Plot uncertainty zones
- **WHEN** `plot_uncertainty_zones(fcod_result, safe_threshold=0.7, uncertain_threshold=0.3)` is called
- **THEN** a `(fig, ax)` tuple is returned
- **AND** the axes shows the `SC` curve with three background-shaded zones (safe / uncertain / unsafe) whose x-extents are where `SC ≥ safe_threshold`, `uncertain_threshold ≤ SC < safe_threshold`, `SC < uncertain_threshold` respectively
- **AND** a `ValueError` is raised if `safe_threshold < uncertain_threshold`

#### Scenario: Removed deprecated plotters raise informative errors
- **WHEN** user code accesses `conformalpy.fcod.plot_stacked_fcod_paired`, `conformalpy.fcod.plot_stacked_fcod_by_class`, or `conformalpy.fcod.plot_stacked_bars_by_class`
- **THEN** an `AttributeError` is raised with a message indicating the function was removed in 0.4.0 and the migration path to the replacement API

#### Scenario: Removed palette constants redirect to canonical location
- **WHEN** user code accesses `conformalpy.fcod.OUTCOME_COLORS`, `conformalpy.fcod.OUTCOME_LABELS`, `conformalpy.fcod.CLASS_HATCH_PATTERNS`, or `conformalpy.fcod.OUTCOME_COLORS_BY_CLASS`
- **THEN** an `AttributeError` is raised with a message pointing to `conformalpy.plots.OUTCOME_COLORS` (etc.) as the single source of truth

### Requirement: Compute Feature-Conditioned Outcome Distributions
The system SHALL compute FCODs showing how conformal outcomes vary with feature values, using the canonical outcome taxonomy (`SC`, `SI`, `TS0`, `TS1`, `MC`, `MU`, `Empty`) for all returned outcome keys, and SHALL share a single authoritative metadata-key set (`META_KEYS`) across `fcod.py` and `confidence_intervals.py` (located at `conformalpy/fcod/_internal.py`).

#### Scenario: Compute basic FCOD
- **WHEN** prediction sets, true labels, and feature values are provided to `compute_fcod`
- **THEN** outcome proportions are computed for each grid point
- **AND** the returned dictionary contains outcome keys from the canonical taxonomy and the `META_KEYS` entries (`grid`, `n_samples`, `feature_name`, `method`)

#### Scenario: Compute smoothed FCOD
- **WHEN** smoothing parameters are provided to `compute_fcod_smoothed`
- **THEN** smoothed FCODs are computed and normalized to sum to 1.0 at every grid point
- **AND** the same canonical outcome taxonomy is used as in `compute_fcod`
- **AND** the renormalization helper used is `conformalpy.fcod._internal.renormalize_outcomes` (single source of truth; not inlined multiple times)

### Requirement: Compute Confidence Intervals
The system SHALL provide confidence intervals for FCOD estimates, sharing the `META_KEYS` constant with the compute module and preserving the canonical outcome taxonomy keys.

#### Scenario: Bootstrap confidence intervals
- **WHEN** `bootstrap_fcod_ci` is called
- **THEN** bootstrap-based confidence intervals are computed for every canonical outcome key present in the base FCOD
- **AND** the returned result uses `META_KEYS` imported from `conformalpy.fcod._internal`

#### Scenario: Analytical confidence intervals
- **WHEN** `pointwise_binomial_ci` is used
- **THEN** analytical binomial confidence intervals (Wilson or Normal) are computed
- **AND** the returned result uses the same canonical outcome keys and `META_KEYS` as the bootstrap path

## ADDED Requirements

### Requirement: Explicit declaration of joblib dependency
The project SHALL declare `joblib` in `pyproject.toml` under `[project].dependencies` because `conformalpy/fcod/confidence_intervals.py` uses `joblib.Parallel` directly.

#### Scenario: joblib is installed with conformalpy
- **WHEN** a user installs conformalpy in a fresh virtual environment with `pip install conformalpy` or `uv add conformalpy`
- **THEN** `joblib` (version `>=1.2`) is installed as a declared dependency
- **AND** `import joblib` succeeds without relying on scikit-learn pulling it transitively

## REMOVED Requirements

### Requirement: Support deprecated paired/by-class stacked FCOD plotters
**Reason**: `plot_stacked_fcod_paired` and `plot_stacked_fcod_by_class` were already marked with `DeprecationWarning` in 0.3.x and are fully subsumed by `plot_stacked_fcod(fcod_by_class=..., ...)`. `plot_stacked_bars_by_class` duplicates `plot_stacked_fcod`'s multi-class mode with only a bar-vs-area rendering difference and is subsumed by `plot_stacked_fcod(kind="bars", fcod_by_class=...)`. Maintaining three code paths for the same visualization is a significant maintenance burden and confuses users.
**Migration**: Replace `plot_stacked_fcod_paired(fcod_by_class, ...)` with `plot_stacked_fcod(fcod_by_class=fcod_by_class, ...)`. Replace `plot_stacked_fcod_by_class({feat: fcod_by_class, ...})` with a loop: `for feat, fcod_by_class in results.items(): plot_stacked_fcod(fcod_by_class=fcod_by_class, ...)`. Replace `plot_stacked_bars_by_class(fcod_by_class, ...)` with `plot_stacked_fcod(kind="bars", fcod_by_class=fcod_by_class, ...)`. An `AttributeError` with the migration message is raised on access during the 0.4.x series.

### Requirement: Re-export taxonomy constants from conformalpy.fcod
**Reason**: `conformalpy.fcod` previously re-exported `OUTCOME_COLORS`, `OUTCOME_COLORS_BY_CLASS`, `OUTCOME_LABELS`, `OUTCOME_LABELS_SHORT`, and `CLASS_HATCH_PATTERNS`. These are now owned by `conformalpy.plots._outcomes_taxonomy` and re-exported from `conformalpy.plots` so there is exactly one source of truth shared between `fcod/` and `plots/`.
**Migration**: Replace `from conformalpy.fcod import OUTCOME_COLORS` with `from conformalpy.plots import OUTCOME_COLORS` (and analogously for the other constants). An `AttributeError` with the migration message is raised on access from `conformalpy.fcod` during the 0.4.x series.
