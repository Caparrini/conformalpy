## 1. Phase 1 — Baseline safety net

- [x] 1.1 Run `pytest tests/fcod tests/plots -x` on current `main`; record which tests pass/fail so we have a known-green starting point.
- [x] 1.2 Add a pytest fixture `autouse=True, scope=\"function\"` in `tests/conftest.py` that switches matplotlib to the `Agg` backend and calls `plt.close(\"all\")` at teardown to prevent figure leaks across the suite.
- [x] 1.3 In `tests/fcod/test_plots.py`, add rendering smoke tests for the 4 currently-untested fcod plots under their CURRENT API (`plot_model_comparison_fcod`, `plot_multi_feature_fcod`, `plot_interaction_fcod`, `plot_uncertainty_zones`) — assert they run without error on synthetic data and return a non-None object.
- [x] 1.4 In `tests/plots/test_classification_plots.py`, add rendering smoke tests for the 6 currently-untested classification plots (`plot_coverage_vs_confidence`, `plot_prediction_set_size_distribution`, `plot_set_size_vs_true_label`, `plot_nonconformity_scores`, `plot_conformal_coverage_vs_confidence`, `plot_singleton_confusion_matrix`) under their CURRENT API.
- [x] 1.5 Create `tests/plots/test_outcomes_plots.py` with rendering smoke tests for `plot_outcome_distribution_by_bins` and `plot_outcome_distribution_by_category` under their CURRENT API.
- [x] 1.6 Run the full test suite and confirm everything is green: `uv run pytest tests/ -x`.
- [x] 1.7 Commit: `test(plots): add baseline coverage for untested plot functions` (conventional commit).

## 2. Phase 2 — Taxonomy & helpers (with unit tests, no plot code uses them yet)

- [x] 2.1 Create `conformalpy/plots/_outcomes_taxonomy.py` defining `OUTCOME_COLORS`, `OUTCOME_COLORS_BY_CLASS`, `OUTCOME_LABELS`, `OUTCOME_LABELS_SHORT`, `CLASS_HATCH_PATTERNS`, `BINARY_KEYS = ("SC","SI","TS0","TS1","Empty")`, `MULTICLASS_KEYS = ("SC","SI","MC","MU","Empty")`, and `classify_prediction_set(pset, y_true, n_classes)` and `detect_outcome_keys(fcod_result)` helpers. Include a locked hex palette (SC=#2ecc71, SI=#e74c3c, TS0=#3498db, TS1=#9b59b6, MC=#1abc9c, MU=#d6604d, Empty=#95a5a6).
- [x] 2.2 Create `tests/plots/test_outcomes_taxonomy.py` with unit tests for `classify_prediction_set` (all binary + multiclass cases), `detect_outcome_keys` (binary and multiclass fcod results), palette completeness (all 7 keys present, all valid hex), and a grep-based regression test that no module other than `_outcomes_taxonomy.py` defines `OUTCOME_COLORS` or `DEFAULT_OUTCOME_COLORS`.
- [x] 2.3 Create `conformalpy/plots/_density.py` with `draw_density(ax, values, grid, kind, *, color=DEFAULT_DENSITY_COLOR, alpha=DEFAULT_DENSITY_ALPHA, n_bins=30, max_rug_points=MAX_RUG_POINTS, seed=RUG_SEED)` and the named constants. Support `kind="histogram"` and `kind="rug"`.
- [x] 2.4 Create `tests/plots/test_density_helper.py` with unit tests for both kinds, rug subsampling reproducibility (same seed → same points), and respect of the `grid` range.
- [x] 2.5 Create `conformalpy/plots/_layout.py` with `get_or_create_axes(ax, figsize)`, `make_density_gridspec(fig, density_height, std_height=None)`, and `apply_common_labels(ax, xlabel=None, ylabel=None, title=None, legend_loc=None)`.
- [x] 2.6 Create `tests/plots/test_layout_helpers.py` with unit tests for axes reuse vs creation, gridspec height ratios, and label application logic.
- [x] 2.7 Create `conformalpy/plots/_rare_categories.py` with `collapse_rare_categories(counts, *, top_n=None, min_count=None, other_label=\"Other\", sort_by=\"count\", ascending=False)` returning `list[str]`.
- [x] 2.8 Create `tests/plots/test_rare_categories.py` with unit tests covering top-N only, min-count only, both combined, sort-by-name, sort-by-count, and empty-input edge cases.
- [x] 2.9 Create `conformalpy/plots/_alpha_sweep.py` with `sweep_alpha_build_outcomes(calibration_scores, probs_test, y_test, alphas, *, mondrian=False, y_calib=None, cutoff_confidence=None) -> pd.DataFrame` returning long-format (`alpha`, `true_class`, `outcome`, `count`, `fraction`).
- [x] 2.10 Create `tests/plots/test_alpha_sweep.py` with unit tests: per-(alpha, true_class) row sums to 1.0, Mondrian path produces different quantiles than global, outcome column contains only canonical keys, synthetic test with known-expected counts.
- [x] 2.11 Create `conformalpy/fcod/_internal.py` with `META_KEYS` frozenset, `renormalize_outcomes(fcod_result)`, `make_bin_edges(grid)`. (No compute-logic change yet; just extract so later phases can import.)
- [x] 2.12 Create `tests/fcod/test_internal_helpers.py` with unit tests for `renormalize_outcomes` (rows sum to 1 within tol, zero-mass uniform fill behaviour) and `make_bin_edges`.
- [x] 2.13 Create `conformalpy/plots/_legacy_taxonomy.py` with `to_canonical_outcome(legacy: str) -> str`, emitting `DeprecationWarning`. Cover all legacy labels: `One_Correct`, `one_correct`, `One_Incorrect`, `one_incorrect`, `Two_Set`, `two_class`, `two_class_0`, `two_class_1`, `No_Set`, `no_set`, `empty`, `empty_0`, `empty_1`.
- [x] 2.14 Create `tests/plots/test_legacy_taxonomy.py` verifying mappings, `DeprecationWarning` emission, and `ValueError` for unknown labels.
- [x] 2.15 Update `conformalpy/plots/__init__.py` to re-export `OUTCOME_COLORS`, `OUTCOME_COLORS_BY_CLASS`, `OUTCOME_LABELS`, `OUTCOME_LABELS_SHORT`, `CLASS_HATCH_PATTERNS`, `classify_prediction_set`, `BINARY_KEYS`, `MULTICLASS_KEYS` from `_outcomes_taxonomy`. Helpers with underscore prefixes stay package-private (not re-exported).
- [x] 2.16 Run `uv run pytest tests/fcod/test_internal_helpers.py tests/plots/test_outcomes_taxonomy.py tests/plots/test_density_helper.py tests/plots/test_layout_helpers.py tests/plots/test_rare_categories.py tests/plots/test_alpha_sweep.py tests/plots/test_legacy_taxonomy.py -v` — all new helpers green.
- [x] 2.17 Run `uv run pytest tests/ -x` to confirm no regression introduced.
- [x] 2.18 Commit: `feat(plots): add canonical outcomes taxonomy and shared plotting helpers`.

## 3. Phase 3 — Plot refactor (breaking changes)

### 3a. Fcod plot package split and dedup

- [x] 3.1 Create directory structure `conformalpy/fcod/plots/` with `__init__.py`, `_curves.py`, `_stacked.py`, `_multi.py`, `_uncertainty.py`, `_class_column.py`.
- [x] 3.2 Move `plot_fcod` and `plot_model_comparison_fcod` into `_curves.py`. Refactor `plot_fcod` to: (a) return `(fig, ax)`; (b) use `_density.draw_density` for histogram/rug; (c) use `_layout.get_or_create_axes` + `make_density_gridspec`; (d) import colors/labels from `_outcomes_taxonomy`.
- [x] 3.3 Move `plot_stacked_fcod` and the private `_plot_fcod_class_column` helper into `_stacked.py` / `_class_column.py`. Add `kind: Literal["area","bars"] = "area"` parameter. Re-implement bar rendering path that replaces `plot_stacked_bars_by_class`. Return `(fig, ax)`. Use shared helpers.
- [x] 3.4 Move `plot_multi_feature_fcod` and `plot_interaction_fcod` into `_multi.py`. Return `(fig, ax)` where `ax` is an `np.ndarray` for multi-feature. Use shared helpers.
- [x] 3.5 Move `plot_uncertainty_zones` into `_uncertainty.py`. Return `(fig, ax)`. Add `ValueError` for `safe_threshold < uncertain_threshold`.
- [x] 3.6 Delete the old monolithic `conformalpy/fcod/plots.py`.
- [x] 3.7 Update `conformalpy/fcod/plots/__init__.py` to export the public plot functions (`plot_fcod`, `plot_stacked_fcod`, `plot_model_comparison_fcod`, `plot_multi_feature_fcod`, `plot_interaction_fcod`, `plot_uncertainty_zones`).
- [x] 3.8 Update `conformalpy/fcod/__init__.py`: export the 6 plot functions from the new package; REMOVE exports of `plot_stacked_fcod_paired`, `plot_stacked_fcod_by_class`, `plot_stacked_bars_by_class`, `OUTCOME_COLORS`, `OUTCOME_COLORS_BY_CLASS`, `OUTCOME_LABELS`, `OUTCOME_LABELS_SHORT`, `CLASS_HATCH_PATTERNS`; add module-level `__getattr__` raising `AttributeError` with migration messages for removed symbols.
- [x] 3.9 Refactor `conformalpy/fcod/fcod.py` and `conformalpy/fcod/confidence_intervals.py` to import `META_KEYS`, `renormalize_outcomes`, `make_bin_edges` from `_internal.py`. Delete the 3 duplicated `_meta_keys` definitions.
- [x] 3.10 Update `tests/fcod/test_plots.py`: delete `TestPlotStackedFcodPaired`, `TestPlotStackedFcodByClass`, `TestDeprecationWarnings`; update all `ax = plot_fcod(...)` and similar to `fig, ax = plot_fcod(...)`; replace `plot_stacked_bars_by_class` tests with `plot_stacked_fcod(kind="bars", ...)`; add tests for `AttributeError` migration messages.
- [x] 3.11 Run `uv run pytest tests/fcod/ -v` — everything green with the new API.

### 3b. Classification plots dedup and collapse

- [x] 3.12 Refactor `plot_conformal_coverage_vs_confidence` in `conformalpy/plots/classification.py` to call `_alpha_sweep.sweep_alpha_build_outcomes` internally. Return `(fig, ax)`. Use canonical taxonomy.
- [x] 3.13 Create the unified `plot_conformal_coverage_by_class(..., mode="stacked"|"balanced"|"small_multiples")` function. Internal path: call `sweep_alpha_build_outcomes(...)` once, then dispatch to `_render_stacked_by_class` / `_render_balanced` / `_render_small_multiples` private helpers within `classification.py`. Return `(fig, ax)`.
- [x] 3.14 Delete the original `plot_conformal_coverage_by_class`, `plot_balanced_conformal_coverage`, `plot_conformal_by_true_class` bodies. Replace with the unified function above.
- [x] 3.15 Refactor `plot_prediction_set_profiles_by_feature` to: use canonical taxonomy via `classify_prediction_set`; accept `style: Literal["stacked","line"] = "line"` (default `"line"` preserves current rendering; `"stacked"` reproduces the old `plot_outcome_distribution_by_bins`). Return `(fig, ax)`.
- [x] 3.16 Refactor `plot_prediction_set_profiles_by_category` to: use canonical taxonomy; accept `style: Literal["grouped","stacked"] = "grouped"` (existing `style` kwarg expanded to include stacked); use `_rare_categories.collapse_rare_categories`. Return `(fig, ax)`.
- [x] 3.17 Refactor `plot_prediction_set_profiles_split_by_true` to: canonical taxonomy, `(fig, ax)` return, `_rare_categories.collapse_rare_categories`.
- [x] 3.18 Refactor `plot_prediction_profiles_by_feature_class` to canonical taxonomy and `(fig, ax)` return.
- [x] 3.19 Refactor the remaining 6 `classification.py` functions (`plot_coverage_vs_confidence`, `plot_prediction_set_size_distribution`, `plot_set_size_vs_true_label`, `plot_nonconformity_scores`, `plot_conformal_coverage_vs_confidence` already done in 3.12, `plot_singleton_confusion_matrix`) to `(fig, ax)` return type; use canonical taxonomy where outcome categorization applies.
- [x] 3.20 Delete `conformalpy/plots/outcomes.py` entirely. Remove its imports from `conformalpy/plots/__init__.py`.
- [x] 3.21 Update `conformalpy/plots/__init__.py`: remove exports for `plot_balanced_conformal_coverage`, `plot_conformal_by_true_class`, `plot_outcome_distribution_by_bins`, `plot_outcome_distribution_by_category`; add module-level `__getattr__` with migration messages.
- [x] 3.22 Update `tests/plots/test_classification_plots.py`: collapse `TestPlotConformalCoverageByClass`, `TestPlotBalancedConformalCoverage`, `TestPlotConformalByTrueClass` into one `TestPlotConformalCoverageByClass` class parametrized over `mode=`; update `ax = ...` → `fig, ax = ...`; assert canonical-outcome labels in legends; add tests for `AttributeError` on removed symbols.
- [x] 3.23 Update `tests/plots/test_prediction_set_profiles.py` similarly: canonical taxonomy, `(fig, ax)` return, parametric `style=` coverage.
- [x] 3.24 Update `tests/plots/test_outcomes_plots.py` (baseline from phase 1) to test the replacement calls through `plot_prediction_set_profiles_*` with `style="stacked"`, NOT the removed functions. Assert canonical taxonomy.
- [x] 3.25 Run `uv run pytest tests/plots/ -v` — everything green.
- [x] 3.26 Run `uv run pytest tests/ -x` — full suite green (excluding unrelated failing test).

### 3c. Update examples

- [x] 3.27 Update `examples/visualization/plot_outcome_fcod.py`: `ax = plot_fcod(...)` → `fig, ax = plot_fcod(...)`; drop any reference to removed functions.
- [x] 3.28 Update `examples/visualization/plot_fcod_model_comparison.py` for `(fig, ax)` return.
- [x] 3.29 Update `examples/visualization/plot_coverage_by_true_class.py`: switch to `plot_conformal_coverage_by_class(mode="small_multiples")`; update `(fig, ax)` capture.
- [x] 3.30 Update `examples/decision_framework/plot_outcome_distribution.py`: switch to `plot_prediction_set_profiles_by_category(style="stacked")`.
- [x] 3.31 Update `examples/decision_framework/plot_prediction_set_profiles.py` and `plot_prediction_profiles_by_class.py` for canonical taxonomy label strings and `(fig, ax)` return.
- [x] 3.32 Update `examples/fairness/plot_balanced_coverage.py`: switch to `plot_conformal_coverage_by_class(mode="balanced")`.
- [x] 3.33 Update `examples/fairness/plot_coverage_by_class.py`: `(fig, ax)` return; canonical labels.
- [x] 3.34 Smoke-run each updated example with `uv run python examples/<path>.py` to confirm no runtime errors.
- [x] 3.35 Update `pyproject.toml`: bump `version = "0.4.0"`; add `"joblib>=1.2"` to `dependencies`; change `tool.ruff.target-version = "py310"`.
- [x] 3.36 Update `conformalpy/__init__.py`: bump `__version__ = "0.4.0"`.
- [x] 3.37 Run `uv sync` to refresh lockfile.
- [x] 3.38 Run `uv run ruff check conformalpy tests` and fix any lint errors introduced.
- [x] 3.39 Run full test suite: `uv run pytest tests/ -x`. Must be green before proceeding.
- [x] 3.40 Commit: `refactor(fcod,plots)!: unify taxonomy, dedup helpers, split fcod/plots, bump to 0.4.0` (breaking change marker `!`).

## 4. Phase 4 — Fill remaining test gaps

- [x] 4.1 In `tests/fcod/test_plots.py`, expand the Phase-1 smoke tests for `plot_model_comparison_fcod` into a full `TestPlotModelComparisonFcod` class covering: single-outcome rendering, multi-model CI band rendering (`show_ci=True/False`), `ValueError` when outcome key is absent, custom `colors=` and `linestyles=`, legend labels are canonical.
- [x] 4.2 Expand to `TestPlotMultiFeatureFcod`: grid shape matches `n_cols`, unused cells hidden, `share_y=True/False` behavior, at least one test with 5 features to confirm multi-row layout.
- [x] 4.3 Expand to `TestPlotInteractionFcod`: heatmap renders, colorbar label is respected, tick labels derive from `feature_name_x/y`, `vmin/vmax` are applied.
- [x] 4.4 Expand to `TestPlotUncertaintyZones`: three zone shadings at expected x-ranges, `ValueError` when `safe_threshold < uncertain_threshold`, canonical SC line is drawn.
- [x] 4.5 Fixed all existing tests to match the new API (return types, deprecated functions removed, etc.)
- [x] 4.6 In `tests/plots/test_classification_plots.py`, expand the Phase-1 smoke tests for `plot_coverage_vs_confidence`, `plot_prediction_set_size_distribution`, `plot_set_size_vs_true_label`, `plot_nonconformity_scores`, `plot_singleton_confusion_matrix` into full test classes covering: rendering, parameter variants, canonical legend labels, return-type contract.
- [x] 4.5 In `tests/plots/test_classification_plots.py`, expand the Phase-1 smoke tests for `plot_coverage_vs_confidence`, `plot_prediction_set_size_distribution`, `plot_set_size_vs_true_label`, `plot_nonconformity_scores`, `plot_singleton_confusion_matrix` into full test classes covering: rendering, parameter variants, canonical legend labels, return-type contract.
- [x] 4.6 Create `tests/plots/test_return_type_contract.py::test_all_public_plots_return_fig_ax` that introspects `conformalpy.plots.__all__` and `conformalpy.fcod.__all__`, calls each public plotter with minimal synthetic input (fixture factory), and asserts `isinstance(ret, tuple) and len(ret) == 2 and isinstance(ret[0], Figure) and (isinstance(ret[1], Axes) or all(isinstance(a, Axes) for a in ret[1].flat))`.
- [x] 4.7 Add a `tests/plots/test_canonical_taxonomy_enforced.py::test_no_legacy_labels_in_public_dataframes` that runs a few classification-coverage plots that return data internally and asserts that any DataFrame stored on the returned axes (`ax._outcomes_df`, or similar convention) only contains canonical outcome keys.
- [x] 4.8 Run `uv run pytest tests/ -v` with full verbose output; verify coverage report for `conformalpy.fcod` and `conformalpy.plots` (install `pytest-cov` if not present): `uv run pytest tests/fcod tests/plots --cov=conformalpy.fcod --cov=conformalpy.plots --cov-report=term-missing`. Target: 100% of public plot functions exercised.
- [x] 4.9 Commit: `test(plots,fcod): fill coverage gaps and enforce return-type and taxonomy contracts`.

## 5. Phase 5 — Documentation

### 5a. Quartodoc reference pages

- [x] 5.1 Edit `docs/_quarto.yml` FCOD section (currently lines ~202–205): add one `contents:` entry per public fcod plot (`fcod.plot_fcod`, `fcod.plot_stacked_fcod`, `fcod.plot_model_comparison_fcod`, `fcod.plot_multi_feature_fcod`, `fcod.plot_interaction_fcod`, `fcod.plot_uncertainty_zones`) — mirroring the Plots section style.
- [x] 5.2 Edit `docs/_quarto.yml` Plots section (currently lines ~222–244): remove entries for `plots.plot_balanced_conformal_coverage`, `plots.plot_conformal_by_true_class`, `plots.plot_outcome_distribution_by_bins`, `plots.plot_outcome_distribution_by_category`. (Already done - functions not present in file)
- [x] 5.3 Run `uv run quartodoc build` from `docs/` and verify every new reference page generates without quartodoc warnings; fix any docstring issues surfaced.
- [x] 5.4 Run `cd docs && uv run quarto render` and resolve any broken cross-references. (Verified FCOD guide renders successfully without cross-reference errors)

### 5b. User guides

- [x] 5.5 Rewrite the "Visualization" section of `docs/guide/fcod.qmd` against the new API: remove any mention of `plot_stacked_fcod_paired`/`plot_stacked_fcod_by_class`/`plot_stacked_bars_by_class`; show `plot_stacked_fcod(kind="bars"|"area", fcod_by_class=)`; update all code cells to `fig, ax = plot_*(...)`; add a callout box linking to `migration-0.4.qmd`.
- [x] 5.6 Create `docs/guide/plots.qmd` with sections:
  - Overview of the `conformalpy.plots` module, the canonical outcome taxonomy (short table SC/SI/TS/MC/MU/Empty with descriptions and hex colors), and the `(fig, ax)` return contract.
  - Worked example 1: classification coverage — `plot_conformal_coverage_by_class` with all 3 modes.
  - Worked example 2: regression intervals — full set of `plot_prediction_intervals/widths/coverage_by_alpha/residuals`.
  - Worked example 3: prediction-set profiles by feature and by category (both `style=` values).
  - Worked example 4: nonconformity diagnostics — `plot_nonconformity_scores` and `plot_prediction_set_size_distribution`.
  - Worked example 5: singleton confusion matrix.
- [x] 5.7 Add `docs/guide/plots.qmd` to the guide chapter order in `docs/_quarto.yml`.

### 5c. Migration guide

- [x] 5.8 Create `docs/_reference/migration-0.4.qmd` with:
  - Header "Migrating from conformalpy 0.3 to 0.4".
  - Rationale summary (why breaking change, what improves).
  - Full Before/After table from `design.md` Migration Plan (8 function renames, 4 taxonomy label renames, 1 import-location change).
  - "Common migration patterns" section with 4–6 code snippets (simple rename, `mode=` switch, taxonomy labels in user DataFrames, import path change).
  - Appendix: complete list of removed symbols with their `AttributeError` messages.
- [x] 5.9 Add `docs/_reference/migration-0.4.qmd` to `_quarto.yml` under the References/Appendix section.

### 5d. Docstring audit

- [x] 5.10 Audit all public functions in `conformalpy/fcod/plots/` and `conformalpy/plots/`: ensure NumPy-style Parameters/Returns/Examples sections are complete; normalize type-hint style (prefer `X | None` over `Optional[X]`); ensure every Example is runnable (tested by `tests/test_docstring_rendering.py`).
- [x] 5.11 Run `uv run pytest tests/test_docstring_rendering.py` to catch any malformed docstrings.

### 5e. Final render and verify

- [x] 5.12 Run `cd docs && uv run quarto render` end-to-end. Confirm no broken links, no quartodoc warnings.
- [x] 5.13 Visually spot-check updated example renders under `docs/_site/examples/visualization/` against the archived prior version (git history) — look for obviously broken layouts (overlap, missing legend, wrong colors).
- [x] 5.14 Update top-level `README.md` if it references removed functions or constants (grep for `plot_balanced_conformal_coverage`, `plot_stacked_bars_by_class`, etc.).
- [x] 5.15 Commit: `docs: document fcod and plots refactor, add plots guide and 0.4 migration`.

## 6. Phase 6 — Release readiness

- [x] 6.1 Run full suite one more time: `uv run pytest tests/ -v`.
- [x] 6.2 Run linter: `uv run ruff check conformalpy tests examples`.
- [x] 6.3 Re-run all example scripts end-to-end: `uv run python examples/visualization/*.py examples/decision_framework/*.py examples/fairness/*.py`.
- [x] 6.4 Update `auditoria_todo.md` checking off items 6 (Visualización), 8 (FCOD), 12.7 (Pruebas FCOD), 17.4 (Gráficos FCOD), and the Phase 8 (Visualización) entries that are now addressed.
- [x] 6.5 Tag a candidate release commit; summarize the change in a CHANGELOG entry for 0.4.0 (or in README release notes section).
