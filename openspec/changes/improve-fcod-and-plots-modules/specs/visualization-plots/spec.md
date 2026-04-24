## MODIFIED Requirements

### Requirement: Plot Classification Coverage
The system SHALL provide plotting functions for analyzing conformal classification coverage, all returning `(fig, ax)` tuples where `fig` is a `matplotlib.figure.Figure` and `ax` is a single `Axes` or `numpy.ndarray` of `Axes` (for grid layouts), all using the canonical outcome taxonomy (`SC`, `SI`, `TS0`, `TS1`, `MC`, `MU`, `Empty`), and all sharing the internal alpha-sweep helper (`conformalpy/plots/_alpha_sweep.py`) so the Mondrian and per-class prediction-set construction logic is defined exactly once.

#### Scenario: Plot coverage vs confidence from a prebuilt summary
- **WHEN** `plot_coverage_vs_confidence(summary_df)` is called with a DataFrame containing per-alpha outcome proportions
- **THEN** a `(fig, ax)` tuple is returned
- **AND** a stacked-area rendering of the canonical outcomes vs confidence is shown
- **AND** the coverage line is overlaid with a secondary-axis label

#### Scenario: Plot prediction set size distribution
- **WHEN** `plot_prediction_set_size_distribution(prediction_sets)` is called
- **THEN** a `(fig, ax)` tuple is returned
- **AND** a countplot of distinct prediction-set sizes is displayed

#### Scenario: Plot set size vs true label
- **WHEN** `plot_set_size_vs_true_label(prediction_sets, y_true)` is called
- **THEN** a `(fig, ax)` tuple is returned
- **AND** a stacked bar chart showing true-label composition per set size is displayed

#### Scenario: Plot nonconformity scores
- **WHEN** `plot_nonconformity_scores(y_calib, scores_calib, y_test, scores_test, qhat)` is called
- **THEN** a `(fig, ax)` tuple is returned
- **AND** a scatter of scores is drawn with a horizontal reference line at `qhat`

#### Scenario: Plot coverage by class across alphas in stacked mode
- **WHEN** `plot_conformal_coverage_by_class(calibration_scores, probs_test, y_test, alphas=alphas, mode="stacked")` is called
- **THEN** a `(fig, ax)` tuple is returned with `ax` being a single `Axes`
- **AND** a stacked-area chart of canonical-outcome proportions vs alpha is rendered per class
- **AND** the internal path calls `sweep_alpha_build_outcomes(...)` exactly once

#### Scenario: Plot coverage by class in balanced mode
- **WHEN** `plot_conformal_coverage_by_class(..., mode="balanced")` is called on binary classification input
- **THEN** a `(fig, ax)` tuple is returned with `ax` being a single `Axes`
- **AND** per-class outcome fractions are weighted 50/50 (equivalent to the previous `plot_balanced_conformal_coverage`)
- **AND** a `ValueError` is raised when `mode="balanced"` is used with multiclass input (`n_classes > 2`)

#### Scenario: Plot coverage by class in small-multiples mode
- **WHEN** `plot_conformal_coverage_by_class(..., mode="small_multiples", class_names=["neg","pos"])` is called on binary classification input
- **THEN** a `(fig, ax)` tuple is returned with `ax` being a 1D numpy array of `Axes` (length 2)
- **AND** each axes renders one class's coverage-vs-alpha curves using the canonical taxonomy
- **AND** a `ValueError` is raised when `mode="small_multiples"` is used with multiclass input (`n_classes > 2`)

#### Scenario: Plot conformal coverage vs confidence across alphas
- **WHEN** `plot_conformal_coverage_vs_confidence(calibration_scores, probs_test, y_test, alphas=alphas)` is called
- **THEN** a `(fig, ax)` tuple is returned
- **AND** a stacked-area chart of canonical-outcome proportions vs confidence (1 - alpha) is rendered
- **AND** an empirical coverage line is overlaid

#### Scenario: Plot singleton confusion matrix
- **WHEN** `plot_singleton_confusion_matrix(prediction_sets, y_true, class_names=names)` is called
- **THEN** a `(fig, ax)` tuple is returned where `ax` is a 1D array of two `Axes`
- **AND** the first axes shows a heatmap of the singleton confusion matrix
- **AND** the second axes shows a stacked bar chart with `SC`/`SI` composition per true class using canonical colors

### Requirement: Plot Regression Intervals
The system SHALL provide plotting functions for analyzing conformal regression intervals, all returning `(fig, ax)` tuples (already the case in `plots/regression.py`).

#### Scenario: Plot prediction intervals
- **WHEN** `plot_prediction_intervals(y_true, intervals, y_pred=y_pred, sort_by="y_true", max_samples=100)` is called
- **THEN** a `(fig, ax)` tuple is returned
- **AND** the axes shows intervals as error bars with true values marked and covered/uncovered samples colored differently

#### Scenario: Plot interval widths
- **WHEN** `plot_interval_widths(intervals, bins=30, show_stats=True)` is called
- **THEN** a `(fig, ax)` tuple is returned
- **AND** the axes shows a histogram of interval widths
- **AND** when `show_stats=True` summary statistics (mean, median) are annotated

#### Scenario: Plot coverage by alpha
- **WHEN** `plot_coverage_by_alpha(alphas, coverages, widths=widths, show_target=True)` is called
- **THEN** a `(fig, ax)` tuple is returned
- **AND** the axes shows empirical coverage vs alpha with the target (1 - alpha) reference line
- **AND** when `widths` is provided, interval width is plotted on a twin y-axis

#### Scenario: Plot residuals vs intervals
- **WHEN** `plot_residuals_vs_intervals(y_true, y_pred, intervals, highlight_uncovered=True)` is called
- **THEN** a `(fig, ax)` tuple is returned
- **AND** the axes shows |residual| vs half-interval-width, colored by covered/uncovered

### Requirement: Plot Outcome Distributions
The system SHALL provide plotting functions for analyzing prediction-set outcome distributions across bins of a numeric feature or across categories, using the canonical outcome taxonomy and returning `(fig, ax)` tuples. The API SHALL be the two unified functions `plot_prediction_set_profiles_by_feature` and `plot_prediction_set_profiles_by_category`, each accepting a `style` parameter to switch between line-plot and stacked-bar renderings. The rare-category collapse logic SHALL be shared across both functions via `conformalpy/plots/_rare_categories.py`.

#### Scenario: Plot outcome profiles by numeric feature as stacked bars
- **WHEN** `plot_prediction_set_profiles_by_feature(feature_values, prediction_sets, y_true, bins=10, style="stacked")` is called
- **THEN** a `(fig, ax)` tuple is returned
- **AND** the axes shows a stacked bar for each bin with the canonical outcome colors and a `SC+SI+TS0+TS1+Empty` composition (binary) or `SC+SI+MC+MU+Empty` (multiclass) summing to 1
- **AND** a sample-count overlay is optionally shown on a twin axis

#### Scenario: Plot outcome profiles by numeric feature as lines
- **WHEN** `plot_prediction_set_profiles_by_feature(feature_values, prediction_sets, y_true, bins=10, style="line")` is called
- **THEN** a `(fig, ax)` tuple is returned
- **AND** the axes shows one line per canonical outcome representing its proportion across bins

#### Scenario: Plot outcome profiles by category with rare-category collapse
- **WHEN** `plot_prediction_set_profiles_by_category(cat_values, prediction_sets, y_true, top_n=5, other_label="Other")` is called on categorical data with >5 categories
- **THEN** a `(fig, ax)` tuple is returned
- **AND** categories outside the top-5-by-count are collapsed into a single `"Other"` bar
- **AND** the collapse uses the shared helper `conformalpy.plots._rare_categories.collapse_rare_categories`
- **AND** the categorical outcomes use the canonical taxonomy

#### Scenario: Plot outcome profiles split by true label
- **WHEN** `plot_prediction_set_profiles_split_by_true(cat_values, prediction_sets, y_true, ncols=3)` is called
- **THEN** a `(fig, ax)` tuple is returned where `ax` is a 2D numpy array of `Axes`
- **AND** each panel shows the category profile restricted to one true-label value
- **AND** unused grid cells are hidden

### Requirement: Plot Prediction Profiles Split by Feature Class
The system SHALL provide `plot_prediction_profiles_by_feature_class` with the canonical taxonomy and `(fig, ax)` return contract.

#### Scenario: Plot prediction profiles by feature, split by true class
- **WHEN** `plot_prediction_profiles_by_feature_class(feature_values, prediction_sets, y_true, bins=10, split_by="true")` is called on binary classification input
- **THEN** a `(fig, ax)` tuple is returned where `ax` is a 1D array of two `Axes`
- **AND** each axes shows 6 canonical-outcome proportion lines (`SC`, `SI`, `TS0`, `TS1`, `Empty`, totals) per bin for one true class
- **AND** when `show_histogram=True` a feature histogram is drawn below each axes

## ADDED Requirements

### Requirement: Canonical taxonomy constants are single-sourced and package-exported
The package SHALL expose the canonical outcome taxonomy constants (`OUTCOME_COLORS`, `OUTCOME_COLORS_BY_CLASS`, `OUTCOME_LABELS`, `OUTCOME_LABELS_SHORT`, `CLASS_HATCH_PATTERNS`) from `conformalpy.plots` as the single source of truth for both the `plots/` and `fcod/` plot modules. All rendering code in both packages SHALL import these constants from `conformalpy.plots._outcomes_taxonomy` (or, equivalently, from the public `conformalpy.plots` namespace).

#### Scenario: Taxonomy constants importable from conformalpy.plots
- **WHEN** `from conformalpy.plots import OUTCOME_COLORS, OUTCOME_LABELS` is executed
- **THEN** both symbols are available
- **AND** `OUTCOME_COLORS` contains keys `"SC"`, `"SI"`, `"TS0"`, `"TS1"`, `"MC"`, `"MU"`, `"Empty"`
- **AND** each value is a valid matplotlib color string (hex)

#### Scenario: Internal rendering uses a single palette
- **WHEN** any stacked plot is rendered in either `fcod/` or `plots/`
- **THEN** the hex color used for outcome key `k` is exactly `conformalpy.plots.OUTCOME_COLORS[k]`
- **AND** no duplicate palette dictionary exists elsewhere in the codebase (verified by a test that introspects module-level constants)

### Requirement: Shared density helper for fcod plots
The system SHALL provide an internal helper `conformalpy.plots._density.draw_density` used by every fcod plot function that accepts `show_density=True`. The helper SHALL support `kind` values `"histogram"` and `"rug"`, SHALL respect named constants `MAX_RUG_POINTS = 5000`, `RUG_SEED = 42`, `DEFAULT_DENSITY_COLOR = "#888888"`, `DEFAULT_DENSITY_ALPHA = 0.6`, and SHALL be the only place where density rendering is implemented in either `fcod/` or `plots/`.

#### Scenario: Histogram density rendering
- **WHEN** `draw_density(ax, feature_values, grid, kind="histogram", n_bins=30)` is called
- **THEN** a histogram of `feature_values` is drawn on `ax` spanning the range of `grid`
- **AND** the histogram uses `DEFAULT_DENSITY_COLOR` and `DEFAULT_DENSITY_ALPHA` when not overridden

#### Scenario: Rug density rendering
- **WHEN** `draw_density(ax, feature_values, grid, kind="rug")` is called with `len(feature_values) > MAX_RUG_POINTS`
- **THEN** the rug uses a reproducibly-subsampled set of exactly `MAX_RUG_POINTS` points with seed `RUG_SEED`

### Requirement: Shared alpha-sweep helper
The system SHALL provide an internal helper `conformalpy.plots._alpha_sweep.sweep_alpha_build_outcomes(calibration_scores, probs_test, y_test, alphas, *, mondrian=False, y_calib=None, cutoff_confidence=None) -> pandas.DataFrame` that sweeps over alphas, builds prediction sets (supporting Mondrian per-class calibration), and returns a long-format DataFrame with columns `alpha`, `true_class`, `outcome`, `count`, `fraction`. All classification plots that loop over alphas SHALL use this helper.

#### Scenario: Alpha sweep returns canonical outcomes
- **WHEN** `sweep_alpha_build_outcomes(scores, probs, y, alphas=[0.1, 0.2, 0.3])` is called on binary classification input
- **THEN** the returned DataFrame's `outcome` column contains only the canonical keys `{"SC", "SI", "TS0", "TS1", "Empty"}`
- **AND** the rows for each `(alpha, true_class)` pair sum to `1.0` over all outcomes (within floating-point tolerance)

#### Scenario: Mondrian alpha sweep
- **WHEN** `sweep_alpha_build_outcomes(..., mondrian=True, y_calib=y_calib)` is called
- **THEN** per-class quantiles are computed from `(scores, y_calib)` and applied per sample based on predicted class
- **AND** the returned DataFrame has the same schema as the non-Mondrian path

### Requirement: Shared rare-category collapse helper
The system SHALL provide an internal helper `conformalpy.plots._rare_categories.collapse_rare_categories(counts, *, top_n=None, min_count=None, other_label="Other", sort_by="count", ascending=False) -> list[str]` that returns an ordered list of category names for plotting, collapsing categories outside the top-N or below `min_count` into a single `other_label` entry.

#### Scenario: Top-N collapse
- **WHEN** `collapse_rare_categories(counts, top_n=3)` is called with 10 distinct categories
- **THEN** the result has at most 4 entries (top 3 + `"Other"`)
- **AND** the "Other" entry aggregates counts from all categories ranked below top 3

#### Scenario: Min-count collapse
- **WHEN** `collapse_rare_categories(counts, min_count=5)` is called with some categories having counts < 5
- **THEN** categories with counts below 5 are aggregated into a single `"Other"` entry

### Requirement: Global return-type contract enforced by tests
The test suite SHALL include a global contract test that imports every public plot function in `conformalpy.plots` and `conformalpy.fcod`, calls each on minimal synthetic data, and asserts the return value is a 2-tuple `(fig, ax)` where `fig` is an instance of `matplotlib.figure.Figure` and `ax` is either `matplotlib.axes.Axes` or an `np.ndarray` whose elements are all `Axes` instances.

#### Scenario: Contract test runs for every public plot
- **WHEN** the test `tests/plots/test_return_type_contract.py::test_all_public_plots_return_fig_ax` is executed
- **THEN** every public plotter in both modules passes the structural assertion
- **AND** the test fails if a new public plotter is added without complying with the contract

## REMOVED Requirements

### Requirement: Support plot_balanced_conformal_coverage as a standalone function
**Reason**: Near-duplicate of `plot_conformal_coverage_by_class` differing only in how per-class fractions are weighted. Maintaining three separate functions (`plot_conformal_coverage_by_class`, `plot_balanced_conformal_coverage`, `plot_conformal_by_true_class`) for three layouts of the same data produces ~500 lines of triplicated code. They are unified under `plot_conformal_coverage_by_class(..., mode="stacked"|"balanced"|"small_multiples")`.
**Migration**: Replace `plot_balanced_conformal_coverage(scores, probs, y, alphas=alphas)` with `plot_conformal_coverage_by_class(scores, probs, y, alphas=alphas, mode="balanced")`. During 0.4.x, accessing `conformalpy.plots.plot_balanced_conformal_coverage` raises `AttributeError` with the migration message.

### Requirement: Support plot_conformal_by_true_class as a standalone function
**Reason**: Near-duplicate of `plot_conformal_coverage_by_class` rendering as small-multiples grid.
**Migration**: Replace `plot_conformal_by_true_class(scores, probs, y, alphas=alphas, class_names=names)` with `plot_conformal_coverage_by_class(scores, probs, y, alphas=alphas, class_names=names, mode="small_multiples")`. During 0.4.x, accessing `conformalpy.plots.plot_conformal_by_true_class` raises `AttributeError` with the migration message.

### Requirement: Support plot_outcome_distribution_by_bins and plot_outcome_distribution_by_category as standalone functions
**Reason**: Duplicates of `plot_prediction_set_profiles_by_feature` and `plot_prediction_set_profiles_by_category` differing in taxonomy (used the legacy `SC/SI/TS0/TS1/Empty` already-canonical taxonomy but with a different color palette). The canonical `_outcomes_taxonomy` now unifies both palettes. The rendering difference (stacked bars vs lines) is exposed via the new `style=` parameter on the unified functions.
**Migration**: Replace `plot_outcome_distribution_by_bins(f, psets, y, n_bins=10)` with `plot_prediction_set_profiles_by_feature(f, psets, y, bins=10, style="stacked")`. Replace `plot_outcome_distribution_by_category(c, psets, y, top_n=5)` with `plot_prediction_set_profiles_by_category(c, psets, y, top_n=5, style="stacked")`. During 0.4.x, accessing these names raises `AttributeError` with the migration message.
