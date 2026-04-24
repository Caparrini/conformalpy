## Why

The `conformalpy/fcod/` and `conformalpy/plots/` modules are core to the library's value proposition — FCOD is highlighted in the README as "an original contribution of conformalpy" — but years of iteration have left them in a state that is hard to maintain and hard to document:

- **Two deprecated FCOD plotters still shipped** (`plot_stacked_fcod_paired`, `plot_stacked_fcod_by_class`) already superseded by `plot_stacked_fcod(fcod_by_class=...)` but still exported, tested and contributing ~290 lines of dead code to a 1790-line monolithic `fcod/plots.py`.
- **Four different taxonomies for the same concept**: `SC/SI/TS0/TS1/Empty` (fcod), `One_Correct/Two_Set/No_Set` (classification.py #5/#7/#8/#9), `one_correct/two_class/no_set` (classification.py #11/#12), `one_correct/two_class_0/empty_1` (classification.py #14). Users cannot cross-reference plots.
- **Two diverging color palettes for the same outcomes** (`fcod/plots.py:OUTCOME_COLORS` with `SC=#2ecc71` vs `plots/outcomes.py:DEFAULT_OUTCOME_COLORS` with `SC=#2ca02c`) produce visually inconsistent figures in the same publication.
- **Heavy duplication**: density rendering (histogram/rug) logic copy-pasted 5× in `fcod/plots.py`; alpha-sweep + per-class prediction-set construction copy-pasted 3× in `classification.py` (L357, L525, L724); rare-category collapse pattern duplicated 3× across `classification.py` and `outcomes.py`; `_meta_keys` set literal duplicated 3× between `fcod.py` and `confidence_intervals.py`.
- **Test gaps**: 4 of 10 public fcod plot functions are untested (`plot_model_comparison_fcod`, `plot_multi_feature_fcod`, `plot_interaction_fcod`, `plot_uncertainty_zones`); 6 of 13 `plots/classification.py` functions untested; both `plots/outcomes.py` functions have no dedicated test file.
- **Documentation gaps**: `docs/_quarto.yml` registers one aggregate page for `fcod` (no per-function pages — in contrast with `plots/` which has 19 individual pages); there is no user guide for `plots/`; docstring style is inconsistent (mix of `Optional[X]` and `X | None`; missing Returns sections in several `classification.py` functions).
- **Return-type contract is mixed**: `plots/*` returns `(fig, ax)`, `fcod/plots.py` returns `ax`, sometimes `(ax, density_ax)`, sometimes `Figure`.

These modules are user-facing contact surfaces for every FCOD and conformal-classification workflow. Fixing them now — while the library is still pre-1.0 (`0.3.0`) — is significantly cheaper than after a stable release. The user has flagged this as priority and delicate work.

## What Changes

### Removals (BREAKING)
- **BREAKING** Remove `plot_stacked_fcod_paired` from `conformalpy.fcod` (already `DeprecationWarning`-marked). Superseded by `plot_stacked_fcod(fcod_by_class=...)`.
- **BREAKING** Remove `plot_stacked_fcod_by_class` from `conformalpy.fcod`. Superseded by looping `plot_stacked_fcod` over features with `fcod_by_class=`.
- **BREAKING** Remove (or privatize) `plot_stacked_bars_by_class` — it duplicates `plot_stacked_fcod`'s multi-class mode with only a bar/area rendering difference. Merge the bar-rendering option into `plot_stacked_fcod` via a new `kind="area"|"bars"` parameter.
- **BREAKING** Collapse the three near-identical classification plotters (`plot_conformal_coverage_by_class`, `plot_balanced_conformal_coverage`, `plot_conformal_by_true_class`) into one `plot_conformal_coverage_by_class(..., mode="stacked"|"balanced"|"small_multiples")`. Keep all three visual outputs available under this unified API.
- **BREAKING** Remove `plot_outcome_distribution_by_bins` and `plot_outcome_distribution_by_category` from `plots/outcomes.py` in favor of the unified `plot_prediction_set_profiles_by_feature` / `plot_prediction_set_profiles_by_category` (now rewritten to use the canonical taxonomy).

### Canonical taxonomy and styling
- **BREAKING** Adopt a single canonical outcome taxonomy across all plotting code: `SC` (Single Correct), `SI` (Single Incorrect), `TS<k>` (Two-Set with true class `k`; binary produces `TS0`/`TS1`), `MC` (Multi-Correct, multiclass only), `MU` (Multi-Uncertain, multiclass only), `Empty`. All plots in both modules use this taxonomy.
- Create a single authoritative module `conformalpy/plots/_outcomes_taxonomy.py` that owns: the `OUTCOME_COLORS` palette, `OUTCOME_LABELS`, `OUTCOME_LABELS_SHORT`, `CLASS_HATCH_PATTERNS`, `classify_prediction_set(pset, y_true, n_classes) -> str`, and the outcome-key detection helper. `fcod/plots.py` and `plots/*.py` both import from here. Old module-level constants in `fcod/plots.py` are removed.

### Return-type normalization
- **BREAKING** Every public plotting function in `conformalpy.fcod` and `conformalpy.plots` returns `(fig, ax)` (tuple of `matplotlib.figure.Figure` and the main `Axes`/`list[Axes]` for grid layouts). Existing callers that captured only `ax` from fcod plots will break and require a one-line migration.

### Deduplication (internal)
- Extract `conformalpy/plots/_density.py` with `draw_density(ax, feature_values, grid, kind, *, color, alpha, height, n_bins, max_rug_points, seed)` — removes the 5 copy-pasted density blocks in `fcod/plots.py`.
- Extract `conformalpy/plots/_layout.py` with `get_or_create_axes(ax, figsize)`, `make_density_gridspec(...)`, `apply_common_fcod_labels(ax, fcod_result, xlabel, ylabel, title)` helpers.
- Extract `conformalpy/plots/_rare_categories.py` with `collapse_rare_categories(df, col, top_n, min_count, other_label, order)` — unifies 3 duplicated blocks.
- Extract `conformalpy/plots/_alpha_sweep.py` with `sweep_alpha_build_outcomes(calibration_scores, probs_test, y_test, alphas, mondrian, y_calib, cutoff_confidence)` returning a long-format DataFrame — removes 3 copy-pasted alpha-sweep blocks in `classification.py`.
- Extract `_meta_keys = frozenset({"grid","n_samples","feature_name","method","confidence_level","method_ci","n_bootstrap"})` to `conformalpy/fcod/_internal.py` (single source of truth). `fcod.py` and `confidence_intervals.py` import from there.
- Split the monolithic `fcod/plots.py` (1790 lines) into `fcod/plots/__init__.py` + thematic modules: `_curves.py` (plot_fcod, plot_model_comparison_fcod), `_stacked.py` (plot_stacked_fcod with `kind=` modes), `_multi.py` (plot_multi_feature_fcod, plot_interaction_fcod), `_uncertainty.py` (plot_uncertainty_zones).

### Tests
- Add rendering + parameter-variant tests for the 4 untested fcod plots (`plot_model_comparison_fcod`, `plot_multi_feature_fcod`, `plot_interaction_fcod`, `plot_uncertainty_zones`).
- Add tests for the 6 untested `plots/classification.py` functions.
- Create `tests/plots/test_outcomes_plots.py` for the (refactored) outcome-distribution plots.
- Add unit tests for every new helper (`draw_density`, `collapse_rare_categories`, `sweep_alpha_build_outcomes`, `classify_prediction_set`).
- Add a regression test that asserts the canonical taxonomy is the ONLY one exposed by public plotters (inspect return-value DataFrame columns, legend labels).

### Documentation (Quarto)
- Add per-function pages for every public fcod plot in `docs/_quarto.yml` (currently only module-level page exists).
- Add a new `docs/guide/plots.qmd` user guide covering the plots module, with one worked example per plot family (classification coverage, regression intervals, outcomes).
- Update `docs/guide/fcod.qmd` to reflect the new API (remove references to deprecated functions, document `plot_stacked_fcod(kind="bars")` and `fcod_by_class=`).
- Add a `docs/_reference/migration-0.4.qmd` page documenting the API changes and one-line migrations for every removed/renamed function.
- Regenerate quartodoc output and fix any broken cross-references.

### Minor housekeeping
- Declare `joblib` explicitly in `pyproject.toml` `[project].dependencies` (currently used by `fcod/confidence_intervals.py` but only transitively available via scikit-learn).
- Align `ruff.target-version` with `requires-python` (both to `py310`).
- Replace in-code magic numbers with named constants: `MAX_RUG_POINTS = 5000`, `ZERO_THRESHOLD = 1e-6`, `DEFAULT_DENSITY_COLOR = "#888888"`, `DEFAULT_DENSITY_ALPHA = 0.6`.

### Version
- Bump `conformalpy` to `0.4.0` to reflect the breaking-change nature of this work (pre-1.0 minor bump semantics).

## Capabilities

### New Capabilities
*(none — all work touches existing capabilities)*

### Modified Capabilities
- `fcod`: remove deprecated plotters, unify the stacked FCOD API, require the canonical taxonomy, require the new `(fig, ax)` return contract, add requirements for previously-undocumented plots (`plot_model_comparison_fcod`, `plot_multi_feature_fcod`, `plot_interaction_fcod`, `plot_uncertainty_zones`).
- `visualization-plots`: collapse the three duplicated class-conditional coverage plots into one with a `mode=` parameter, remove the duplicated outcome-distribution plotters, require the canonical taxonomy and `(fig, ax)` return contract, add requirements for the now-tested six plots (coverage-vs-confidence, set-size distribution, set-size vs true label, nonconformity scores, conformal coverage vs confidence, singleton confusion matrix).
- `prediction-outcomes`: codify the canonical `SC/SI/TS<k>/MC/MU/Empty` taxonomy and the `classify_prediction_set` API as the single source of truth for all prediction-set categorization in the library (binary and multiclass).

## Impact

### Affected public API (BREAKING)
- `conformalpy.fcod`: removes `plot_stacked_fcod_paired`, `plot_stacked_fcod_by_class`; changes signature/behaviour of `plot_stacked_fcod` (new `kind=`, new `fcod_by_class=` now authoritative); return type changes from `ax` / `(ax, density_ax)` / `Figure` → `(fig, ax)` for every public plotter; module constants `OUTCOME_COLORS`, `OUTCOME_COLORS_BY_CLASS`, `CLASS_HATCH_PATTERNS`, `OUTCOME_LABELS`, `OUTCOME_LABELS_SHORT` are removed in favor of `conformalpy.plots.OUTCOME_COLORS` etc. (single source of truth).
- `conformalpy.plots`: removes `plot_outcome_distribution_by_bins`, `plot_outcome_distribution_by_category`, `plot_balanced_conformal_coverage`, `plot_conformal_by_true_class` (collapsed into `plot_conformal_coverage_by_class(mode=)`); category label strings in return DataFrames change from the 4 legacy taxonomies to the canonical one.

### Affected internal code
- `conformalpy/fcod/plots.py` (1790 lines → split into package, expected ~900 total after dedup).
- `conformalpy/fcod/fcod.py` and `conformalpy/fcod/confidence_intervals.py` (extract shared `_meta_keys`).
- `conformalpy/plots/classification.py` (1875 lines → expected ~1000 after dedup + removals).
- `conformalpy/plots/outcomes.py` (560 lines → removed; content moved or deleted).
- New helpers under `conformalpy/plots/` (package-private: `_outcomes_taxonomy.py`, `_density.py`, `_layout.py`, `_rare_categories.py`, `_alpha_sweep.py`).

### Affected tests
- `tests/fcod/test_plots.py`: delete test classes for the two removed functions (`TestPlotStackedFcodPaired`, `TestPlotStackedFcodByClass`, related `TestDeprecationWarnings`); add test classes for the 4 previously-untested fcod plots.
- `tests/plots/test_classification_plots.py`: consolidate the three coverage-by-class test classes into one parametric class; add tests for the 6 untested functions.
- New: `tests/plots/test_outcomes_plots.py`, `tests/plots/test_density_helper.py`, `tests/plots/test_rare_categories.py`, `tests/plots/test_alpha_sweep.py`, `tests/plots/test_outcomes_taxonomy.py`.

### Affected documentation
- `docs/_quarto.yml`: add ~7 new per-function pages under FCOD; update Plots section for renamed/removed functions.
- `docs/guide/fcod.qmd`: rewrite the Visualization section.
- New: `docs/guide/plots.qmd`.
- New: `docs/_reference/migration-0.4.qmd`.

### Affected examples
- `examples/visualization/plot_outcome_fcod.py`, `plot_fcod_model_comparison.py`, `plot_coverage_by_true_class.py`: update to the new `(fig, ax)` return convention and any renamed functions.
- `examples/decision_framework/plot_outcome_distribution.py`, `plot_prediction_set_profiles.py`, `plot_prediction_profiles_by_class.py`: update to canonical taxonomy and merged API.
- `examples/fairness/plot_balanced_coverage.py`, `plot_coverage_by_class.py`: update to the merged `plot_conformal_coverage_by_class(mode=)`.
- `examples/quickstart/plot_multiclass_iris.py`: no change expected (only uses `plot_prediction_set_size_distribution`).

### Dependencies
- Add `joblib>=1.2` to `[project].dependencies` in `pyproject.toml`.
- No new runtime dependencies introduced.

### Version
- Bump to `0.4.0` in `pyproject.toml` and `conformalpy/__init__.py`.

### Risks
- Large diff surface across tests, examples and docs — mitigated by the phased task plan (see `tasks.md`).
- Visual regressions in stacked plots due to palette unification — mitigated by pytest-mpl-style comparison tests (or at minimum, parametric assertions on returned axes elements: patch count, legend entries, tick labels).
- User code depending on the removed constants or functions will break silently if only attribute access is used — mitigated by leaving a temporary `__getattr__` shim in `conformalpy/fcod/__init__.py` that raises a clear `AttributeError` with the migration path for the 0.4.x cycle.
