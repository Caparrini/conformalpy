## Context

`conformalpy/fcod/` and `conformalpy/plots/` are the library's two visualization-and-analysis front doors for FCOD (Feature-Conditioned Outcome Distributions — the library's original contribution) and for standard conformal classification/regression diagnostics. After many iterations they contain:

- `fcod/plots.py`: 1790 lines, 10 public functions, monolithic; 2 deprecated, 4 untested.
- `fcod/fcod.py` and `fcod/confidence_intervals.py`: reasonably clean but share triplicated helpers (`_meta_keys`, outcome-key detection, feature-loop pattern).
- `plots/classification.py`: 1875 lines, 13 public functions; 3 of them (`plot_conformal_coverage_by_class`, `plot_balanced_conformal_coverage`, `plot_conformal_by_true_class`) are near-duplicates differing only in layout; 6 are untested.
- `plots/outcomes.py`: 560 lines, 2 public functions that duplicate concepts already present in `classification.py` but with a different taxonomy and a different color palette.
- `plots/regression.py`: 337 lines, clean and focused — the style template we want to reach for the rest of the package.

Four distinct taxonomies for prediction-set outcomes coexist in the codebase (`SC/SI/TS/Empty`, `One_Correct/Two_Set/No_Set`, `one_correct/two_class/no_set`, `one_correct/two_class_0/empty_1`), and two palettes assign different hex codes to the same outcome (`SC=#2ecc71` vs `SC=#2ca02c`). Return-type conventions are also inconsistent: `plots/*` returns `(fig, ax)`, `fcod/plots.py` returns a mix of `ax`, `(ax, density_ax)` and `Figure`.

The library is pre-1.0 (`0.3.0`). No production code inside `conformalpy` imports from these modules — the only consumers are tests, examples, and user code — so the blast radius is contained. The user has explicitly authorized breaking changes cleaned up in a `0.4.0` bump.

## Goals / Non-Goals

**Goals:**
- Reduce the public plot surface to the set of functions that are actually useful, each with a single, clear purpose.
- Establish exactly one canonical outcome taxonomy (`SC/SI/TS<k>/MC/MU/Empty`), one palette, one label map, and one classifier function — imported from a single package-private module by both `fcod/*` and `plots/*`.
- Extract the repeated plumbing (density rendering, axes/gridspec creation, rare-category collapse, alpha-sweep) into package-private helpers; every public plotter becomes a thin composition on top of these.
- Standardize the return contract of every public plot on `(fig, ax)` where `ax` is an `Axes` for single plots or `list[Axes]`/`np.ndarray[Axes]` for grids.
- Raise test coverage on the plot surface from ~50% to 100% of public functions, including the existing 12 tested ones.
- Produce a coherent Quarto documentation set: per-function pages for every public plot (fcod today has none at the function level), a user guide for `plots/`, an updated `fcod` guide, and a `migration-0.4.qmd` page.
- Deliver the refactor in one coherent change but with a **phased task plan** (baseline tests first, then refactor, then new tests, then docs) so progress is testable at every phase and revert-friendly at the commit level.

**Non-Goals:**
- Not redesigning FCOD mathematics. `compute_fcod`, `compute_fcod_smoothed`, `compute_interaction_fcod`, `bootstrap_fcod_ci`, `pointwise_binomial_ci` keep their signatures and numeric behavior (only internal helpers are shared).
- Not adopting a plotting framework other than matplotlib/seaborn (no plotly, no bokeh).
- Not adding visual-regression golden images (pytest-mpl) — the cost/benefit is unfavorable for a library with many parametric plots; we rely on structural assertions instead (return-type checks, patch/line counts, legend labels).
- Not touching `plots/regression.py` except for the return-type contract check (it already matches the target style).
- Not changing non-plot FCOD public API (`compute_*`, `*_ci` functions). No new computed quantities.
- Not changing how quartodoc is configured (`pkgdown` style stays, `parser: numpy` stays). We only add entries.
- Not addressing the unrelated items in `auditoria_todo.md` beyond the plot-specific subset.

## Decisions

### D1. Canonical outcome taxonomy lives in `conformalpy/plots/_outcomes_taxonomy.py`

**Chosen location:** new package-private module `conformalpy/plots/_outcomes_taxonomy.py`, re-exported publicly as `conformalpy.plots.OUTCOME_COLORS`, `conformalpy.plots.OUTCOME_LABELS`, `conformalpy.plots.classify_prediction_set` etc. Both `fcod/plots/*` and `plots/*` import from it.

**Alternatives considered:**
- `conformalpy/fcod/_outcomes_taxonomy.py`: rejected because `plots/` is the broader consumer; fcod already uses the taxonomy but so do six `plots/classification.py` functions that have nothing to do with fcod.
- New top-level `conformalpy/outcomes.py`: rejected because we already have `conformalpy/outcomes/` (a whole subpackage for outcome categorization). Adding a taxonomy module there could conflict with its public API and it is not a plotting concern.
- Duplicate constants via a dataclass exported from both places: rejected — that is the status quo with a type wrapper; solves nothing.

**Canonical keys:**
- `"SC"` Single-Correct — set size 1, contains true label.
- `"SI"` Single-Incorrect — set size 1, does not contain true label.
- `"TS<k>"` Two-Set with true class `k` — set size 2, used only for binary classification (`TS0` when `y=0`, `TS1` when `y=1`).
- `"MC"` Multi-Correct — set size ≥ 2 and contains true label (multiclass only).
- `"MU"` Multi-Uncertain — set size ≥ 2 and does not contain true label (multiclass only).
- `"Empty"` — empty prediction set.

The `TS0`/`TS1` split is kept (rather than a single `TS`) because the binary-class audit plots rely on it to split correct vs. incorrect attribution of ambiguity. For multiclass, `MC` and `MU` supersede `TS` — there is no `TS<k>` in multiclass output. The public function `classify_prediction_set(pset, y_true, n_classes) -> str` dispatches on `n_classes`.

### D2. Split `fcod/plots.py` into a package

**Chosen structure:**

```
conformalpy/fcod/plots/
    __init__.py          # re-exports the public plot API
    _curves.py           # plot_fcod, plot_model_comparison_fcod
    _stacked.py          # plot_stacked_fcod (with kind="area"|"bars", fcod_by_class=)
    _multi.py            # plot_multi_feature_fcod, plot_interaction_fcod
    _uncertainty.py      # plot_uncertainty_zones
    _class_column.py     # shared private helper (the old _plot_fcod_class_column)
```

Rationale: the 1790-line file is hard to read, hard to review and slow to edit. Four thematic submodules align with the four conceptual plot families. Keeping them package-private (leading underscore) means users still `from conformalpy.fcod import plot_fcod` — the public surface is unchanged by the split.

**Alternatives considered:**
- Keep single file, only deduplicate: rejected — the proximate cause of 5× density duplication is that helpers are defined inline; any serious deduplication requires at least extracting `_density.py`, at which point splitting the rest is low marginal cost.
- Split further (one function per file): rejected — overkill; `plot_fcod` and `plot_model_comparison_fcod` share enough helpers that keeping them together is natural.
- Move `plot_stacked_bars_by_class` into its own module: rejected — we are collapsing it into `plot_stacked_fcod(kind="bars")` anyway.

### D3. Return-type contract: `(fig, ax)` always

**Decision:** every public plot function in both `conformalpy.fcod` and `conformalpy.plots` returns a 2-tuple `(fig, ax)`. For single-axes plots, `ax: Axes`. For grid layouts (e.g. `plot_multi_feature_fcod`, `plot_conformal_coverage_by_class(mode="small_multiples")`, `plot_prediction_set_profiles_split_by_true`), `ax: np.ndarray[Axes]` (as returned by `plt.subplots(nrows, ncols)`).

**Alternatives considered:**
- Return only `ax`: rejected — losing direct access to `fig` forces users to call `ax.get_figure()`, and for grid plots there is no single `ax`.
- Return `(fig, axes_dict)` mapping (e.g. `{"main": ax, "density": ax_density}`): rejected — convenient in some cases (`plot_fcod` with density overlay) but inconsistent with the grid case; breaks the conventional `(fig, ax)` pattern used by matplotlib itself and by `plots/regression.py`. Instead, auxiliary axes are attached as attributes on the main axes (`ax._density_ax`) for advanced users, and primary return is the main axes.

Breaking-change note: this changes the API of `plot_fcod`, `plot_stacked_fcod`, `plot_model_comparison_fcod`, `plot_interaction_fcod`, `plot_uncertainty_zones`, `plot_multi_feature_fcod`, `plot_stacked_bars_by_class`. All tests and examples that do `ax = plot_fcod(...)` are updated to `fig, ax = plot_fcod(...)`.

### D4. Unification of near-duplicate classification plots via `mode=` parameter

**Decision:** collapse three functions into one:

```python
def plot_conformal_coverage_by_class(
    calibration_scores, probs_test, y_test, *,
    alphas=None, cutoff_confidence=None, mondrian=False, y_calib=None,
    mode: Literal["stacked", "balanced", "small_multiples"] = "stacked",
    class_names=None, figsize=None, title=None,
) -> tuple[Figure, Axes | np.ndarray[Axes]]:
```

- `mode="stacked"` (default) → single stacked-area figure (was `plot_conformal_coverage_by_class`).
- `mode="balanced"` → single figure with 50/50 weighting between classes (was `plot_balanced_conformal_coverage`, binary-only — validates in function).
- `mode="small_multiples"` → grid with one axes per class (was `plot_conformal_by_true_class`, binary-only — validates).

The shared internal path is:

```python
df = _alpha_sweep.sweep_alpha_build_outcomes(calibration_scores, probs_test, y_test, alphas, mondrian=mondrian, y_calib=y_calib)
# df has columns: alpha, true_class, outcome (SC/SI/TS0/TS1/Empty), count, fraction
_render_coverage_by_class(df, mode=mode, ax=ax, ...)
```

**Alternatives considered:**
- Keep three separate functions with internal `_alpha_sweep` helper: rejected — still has three near-identical docstrings, three entries in quarto, three places to update when the shared logic changes.
- Use three classes inheriting from a base: rejected — functions + mode is simpler and matches scikit-learn-ish functional style in use elsewhere.

`plot_balanced_conformal_coverage` and `plot_conformal_by_true_class` are removed. The `migration-0.4.qmd` documents the rename.

### D5. Similar collapse for `plot_stacked_fcod`: `kind=` parameter

**Decision:** add `kind: Literal["area", "bars"] = "area"` to `plot_stacked_fcod`. When `kind="bars"` and `fcod_by_class=` is supplied, the output matches the current `plot_stacked_bars_by_class`. `plot_stacked_bars_by_class` is removed.

### D6. Canonical taxonomy re-mapping of `plots/outcomes.py` content

**Decision:** delete `plots/outcomes.py`. Move its two functions, rewritten to use the canonical taxonomy:

- `plot_outcome_distribution_by_bins` → replaced by the already-existing `plot_prediction_set_profiles_by_feature` in `classification.py`, which is rewritten to:
  - Use the canonical `SC/SI/TS<k>/MC/MU/Empty` taxonomy (not `"One-Class Correct"` etc.).
  - Accept `style: Literal["stacked", "line"] = "stacked"` so both the "stacked bars" style of the old `plot_outcome_distribution_by_bins` and the "line" style of the old `plot_prediction_set_profiles_by_feature` are reachable.
- `plot_outcome_distribution_by_category` → replaced by `plot_prediction_set_profiles_by_category` with the same canonical taxonomy + `style=` parameter.

Rationale: four separate functions are two pairs of semantically identical plots. The refactor merges them per data-type (numeric-feature vs categorical-feature) not per visual-style.

### D7. Helper module organization

New package-private helpers under `conformalpy/plots/`:

| Module | Public (package-internal) API | Callers |
|---|---|---|
| `_outcomes_taxonomy.py` | `OUTCOME_COLORS`, `OUTCOME_COLORS_BY_CLASS`, `CLASS_HATCH_PATTERNS`, `OUTCOME_LABELS`, `OUTCOME_LABELS_SHORT`, `BINARY_KEYS`, `MULTICLASS_KEYS`, `classify_prediction_set(pset, y_true, n_classes)`, `detect_outcome_keys(fcod_result)` | both `fcod/plots/*` and `plots/*` |
| `_density.py` | `draw_density(ax, values, grid, kind, **style)` returning `Axes`; constants `MAX_RUG_POINTS`, `DEFAULT_DENSITY_COLOR`, `DEFAULT_DENSITY_ALPHA`, `RUG_SEED` | all fcod plots with `show_density=True` |
| `_layout.py` | `get_or_create_axes(ax, figsize)`, `make_density_gridspec(ax, density_height, std_height=None)`, `apply_common_labels(ax, xlabel, ylabel, title, legend_loc)` | all plot families |
| `_rare_categories.py` | `collapse_rare_categories(counts, *, top_n, min_count, other_label, order)` returning ordered `list[str]` | `plot_prediction_set_profiles_*` functions |
| `_alpha_sweep.py` | `sweep_alpha_build_outcomes(scores, probs, y, alphas, *, mondrian, y_calib, cutoff_confidence)` returning long-format `pd.DataFrame` | `plot_conformal_coverage_vs_confidence`, `plot_conformal_coverage_by_class` |

All helpers are package-private (leading underscore). They are NOT re-exported by `conformalpy.plots.__init__`. External code depending on them is unsupported.

**Fcod-internal helper:**
- `conformalpy/fcod/_internal.py` with `META_KEYS = frozenset({"grid", "n_samples", "feature_name", "method", "confidence_level", "method_ci", "n_bootstrap"})` and helpers for renormalization (`renormalize_outcomes(fcod_result)`) and bin-edge construction (`make_bin_edges(grid)`). Imported by `fcod.py` and `confidence_intervals.py`.

### D8. Backward-compat shim via `__getattr__`

**Decision:** add module-level `__getattr__` to `conformalpy/fcod/__init__.py` that catches attribute access for removed symbols and raises `AttributeError` with the migration path:

```python
_REMOVED_WITH_MIGRATION = {
    "plot_stacked_fcod_paired": "Use plot_stacked_fcod(fcod_by_class=...) (conformalpy >= 0.4.0).",
    "plot_stacked_fcod_by_class": "Loop plot_stacked_fcod over features with fcod_by_class=... (conformalpy >= 0.4.0).",
    "plot_stacked_bars_by_class": "Use plot_stacked_fcod(kind='bars', fcod_by_class=...) (conformalpy >= 0.4.0).",
    # ... + removed constants like OUTCOME_COLORS with redirect to conformalpy.plots.OUTCOME_COLORS
}

def __getattr__(name: str):
    if name in _REMOVED_WITH_MIGRATION:
        raise AttributeError(f"{name!r} was removed in conformalpy 0.4.0. {_REMOVED_WITH_MIGRATION[name]}")
    raise AttributeError(f"module 'conformalpy.fcod' has no attribute {name!r}")
```

Same pattern in `conformalpy/plots/__init__.py` for `plot_balanced_conformal_coverage`, `plot_conformal_by_true_class`, `plot_outcome_distribution_by_bins`, `plot_outcome_distribution_by_category`. Removed in a later `0.5.0` or `1.0`.

**Alternatives considered:**
- Silent removal (no shim): rejected — users get `ImportError` without guidance.
- Keep the deprecated functions as thin wrappers with `DeprecationWarning`: rejected — we explicitly chose "breaking changes limpios" in the proposal input; wrappers perpetuate the taxonomy/return-type mess and add maintenance cost.

### D9. Test strategy: structural assertions, no golden images

**Decision:** tests use pytest + matplotlib Agg backend. For each public plot function we assert:
- Return type is `tuple[Figure, Axes | np.ndarray]`.
- Axes have the expected patch/line counts matching the input shape (e.g. a 5-outcome stacked plot → 5 `PolyCollection`s or 5 stacked bar groups).
- Legend labels are a subset of `OUTCOME_LABELS.values()` or `OUTCOME_LABELS_SHORT.values()` (asserts canonical taxonomy is in effect).
- `ax.get_xlabel()` / `ax.get_ylabel()` / `ax.get_title()` match the parameter or the default fallback.
- `plt.close(fig)` at end of each test to avoid backend leaks (fixture `autouse=True` recommended).

For parameter-variant tests we parametrize over `mode=`, `kind=`, `show_density=`, `show_ci=` etc.

A **global lint test** inspects every public plotter's return value on small synthetic data and asserts it is `(Figure, Axes_or_list_of_Axes)` — guards the return-type contract centrally.

**Alternatives considered:**
- pytest-mpl golden images: rejected — high maintenance (font metrics drift across matplotlib versions), marginal benefit over structural checks, and adds a test dependency. Can be revisited in a future change if visual regressions become an issue.

### D10. Documentation strategy: per-function pages + one guide per module

**Decision:**
- `docs/_quarto.yml`: under the FCOD section, add one entry per public plot (mirroring the current plots section), so every fcod plot gets a dedicated reference page. Keep the aggregate `fcod` module page.
- `docs/guide/fcod.qmd`: rewrite the "Visualization" section against the new API. Delete lines mentioning removed functions. Add a migration callout box with a link to `migration-0.4.qmd`.
- **New** `docs/guide/plots.qmd`: one worked example per plot family (classification coverage, regression intervals, prediction-set profiles, outcome distribution, nonconformity diagnostics, calibration diagnostics). Each example is self-contained and runnable.
- **New** `docs/_reference/migration-0.4.qmd`: table of Before/After for every removed/renamed symbol, plus a "common migration patterns" section.

All examples in `docs/examples/visualization/` are updated and re-rendered.

### D11. Commit & task granularity (phased)

Work is broken into 5 phases in `tasks.md`:

1. **Baseline & safety net**: add tests covering the current behavior of every function that will be refactored (including the ones slated for removal, so the commit that removes them also removes exactly that test class — making intent explicit in diff review).
2. **Taxonomy and helpers**: create `_outcomes_taxonomy.py`, `_density.py`, `_layout.py`, `_rare_categories.py`, `_alpha_sweep.py`, `fcod/_internal.py`. Ship them with 100% unit-test coverage BEFORE any plot uses them.
3. **Plot refactor**: split `fcod/plots.py` into a package; rewrite each plot to compose the new helpers; collapse near-duplicates under `mode=`/`kind=`; remove deprecated and superseded functions; add `__getattr__` shim. Ship the breaking changes plus their tests together.
4. **Test gap-fill**: add tests for the 4 previously-untested fcod plots and 6 untested classification plots; new `tests/plots/test_outcomes_plots.py` for the merged profile plots. Global return-type lint test.
5. **Docs**: quartodoc entries, `guide/plots.qmd`, `guide/fcod.qmd` rewrite, `migration-0.4.qmd`, examples updates, final `quarto render`.

Phase boundaries are intended to be commit boundaries — each phase leaves the test suite green.

### D12. Version & dependency changes

- `pyproject.toml`: bump `version` to `0.4.0`; add `"joblib>=1.2"` to `[project].dependencies`; change `tool.ruff.target-version` to `"py310"` to match `requires-python`.
- `conformalpy/__init__.py`: bump `__version__`.

## Risks / Trade-offs

- **[Risk] Breaking user code in downstream projects.** → Mitigation: the library is pre-1.0 and the user has authorized breaking changes; the `__getattr__` shim gives users a clear migration path on first collision; `migration-0.4.qmd` documents every rename/removal; version bump is visible. The external users of `conformalpy` are few (research + the author's own thesis work).
- **[Risk] Visual regressions invisible to structural tests.** → Mitigation: parametrize structural tests across `mode=`, `kind=`, `show_density=`, `show_ci=`. A quick human visual-review checklist is included at the end of phase 3 (render every updated example in `docs/examples/visualization/` and eyeball against the archived site under `docs/_site/`).
- **[Risk] Taxonomy unification breaks examples that index returned DataFrames by old outcome labels.** → Mitigation: grep for `"One_Correct"`, `"one_correct"`, `"two_class"`, `"No_Set"`, `"Empty"` across `examples/` and update every occurrence in phase 3. A helper `_legacy_to_canonical_outcome(legacy: str) -> str` is available for a single release under `conformalpy.plots._legacy_taxonomy` for user scripts, with a deprecation warning.
- **[Risk] Quartodoc generation fails on per-function pages if docstrings are malformed.** → Mitigation: run `quarto render` locally before merging each docs-related commit; a CI job (`test_docstring_rendering.py` already exists) validates docstring parsing.
- **[Trade-off] `mode=`/`kind=` string parameters vs. enums.** → We use string literals with `Literal[...]` type hints. Rationale: matches existing conformalpy style (`sort_by="count"`, `bin_method="quantile"`), is runtime-introspectable without an Enum class, and matches user expectations from seaborn.
- **[Trade-off] No pytest-mpl visual regression.** → We accept the risk of subtle visual drift to avoid a heavy test dependency; if a visual-regression problem shows up in practice we can add pytest-mpl in a follow-up change scoped to specific critical plots (e.g. FCOD stacked).

## Migration Plan

### For the library (internal)
1. Phase 1–2 land without visible API change; phase 3 is the breaking release.
2. On phase 3 completion: tag `v0.4.0-rc1`, run all examples + docs build, publish release notes from `migration-0.4.qmd` content.
3. `__getattr__` shim remains through the `0.4.x` series. It is removed in `0.5.0`.

### For users (documented in `migration-0.4.qmd`)

| Before (0.3.x) | After (0.4.x) |
|---|---|
| `ax = plot_fcod(...)` | `fig, ax = plot_fcod(...)` |
| `plot_stacked_fcod_paired(fcod_by_class, ...)` | `plot_stacked_fcod(fcod_by_class=..., ...)` |
| `plot_stacked_fcod_by_class(fcod_per_feat_per_class, ...)` | `for feat, fcod_by_class in fcod_per_feat_per_class.items(): plot_stacked_fcod(fcod_by_class=fcod_by_class, ...)` |
| `plot_stacked_bars_by_class(fcod_by_class, ...)` | `plot_stacked_fcod(kind="bars", fcod_by_class=..., ...)` |
| `plot_balanced_conformal_coverage(...)` | `plot_conformal_coverage_by_class(..., mode="balanced")` |
| `plot_conformal_by_true_class(...)` | `plot_conformal_coverage_by_class(..., mode="small_multiples")` |
| `plot_outcome_distribution_by_bins(...)` | `plot_prediction_set_profiles_by_feature(..., style="stacked")` |
| `plot_outcome_distribution_by_category(...)` | `plot_prediction_set_profiles_by_category(..., style="stacked")` |
| Outcome label `"One_Correct"` / `"one_correct"` | `"SC"` |
| Outcome label `"One_Incorrect"` / `"one_incorrect"` | `"SI"` |
| Outcome label `"Two_Set"` / `"two_class"` | `"TS0"` or `"TS1"` (binary) / `"MC"` or `"MU"` (multiclass) |
| Outcome label `"No_Set"` / `"empty"` | `"Empty"` |
| `from conformalpy.fcod import OUTCOME_COLORS` | `from conformalpy.plots import OUTCOME_COLORS` |

### Rollback
- If phase 3 introduces a hard regression, revert the phase-3 commit(s) only. Phases 1–2 (safety-net tests + helpers) stay in place — the new helpers are opt-in and unused without phase 3, so they don't affect the public API.

## Open Questions

1. **Where does `_outcomes_taxonomy.py` expose `classify_prediction_set`?** — Proposed: re-export from both `conformalpy.plots` and `conformalpy.outcomes` (the existing outcomes subpackage). Needs verification that this does not clash with existing `conformalpy.outcomes` names. *Decision to confirm in phase 2 task 2.1 (by inspecting `conformalpy/outcomes/__init__.py`).*
2. **Should `plot_multi_feature_fcod` support `share_x=` in addition to `share_y=`?** — Current behavior is `share_y=False`, no `share_x`. This came up when reviewing missing tests. *Decision: out of scope; add as a follow-up enhancement ticket if tests reveal the need.*
3. **Should the canonical taxonomy expose `TS` without the class suffix for plots that intentionally aggregate over true class?** — Provisional: yes, `"TS"` is an alias for "TS<any>" on the rendering side (legend collapses `TS0`+`TS1` into `TS` when `show_class_split=False`). The returned DataFrame keeps the split keys. *Decision: verify against user examples in phase 3 task 3.4.*
4. **Color palette for `MU` in multiclass** — proposed: `#d6604d` (warm red, distinct from `SI=#e74c3c`). Confirmed visually against colorblind safety (ColorBrewer RdYlGn-5). *Decision: lock in phase 2 task 2.1.*
