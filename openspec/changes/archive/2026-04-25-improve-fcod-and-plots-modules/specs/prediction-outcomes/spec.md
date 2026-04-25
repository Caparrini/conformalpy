## MODIFIED Requirements

### Requirement: Categorize Prediction Outcomes
The system SHALL categorize prediction sets into interpretable outcomes using a single canonical taxonomy shared across the library. The canonical outcome categories are:
- **`SC`** (Single Correct): prediction set of size 1 containing the true label.
- **`SI`** (Single Incorrect): prediction set of size 1 not containing the true label.
- **`TS<k>`** (Two-Set with true class `k`): prediction set of size 2; produced only in binary classification, with `TS0` when `y_true = 0` and `TS1` when `y_true = 1`.
- **`MC`** (Multi-Correct): prediction set of size ≥ 2 containing the true label; produced only in multiclass classification.
- **`MU`** (Multi-Uncertain): prediction set of size ≥ 2 not containing the true label; produced only in multiclass classification.
- **`Empty`**: empty prediction set.

The system SHALL expose a single classification function `classify_prediction_set(pset, y_true, n_classes) -> str` at `conformalpy.plots._outcomes_taxonomy` (re-exported publicly through `conformalpy.plots`) that dispatches on `n_classes` to return one of the canonical keys. All plots, FCOD computations, and outcome-statistics functions in the library SHALL use this classifier.

#### Scenario: Categorize outcomes on binary classification
- **WHEN** `classify_prediction_set(pset, y_true, n_classes=2)` is called for each of the cases: `pset=[y_true]`, `pset=[1-y_true]`, `pset=[0,1]`, `pset=[]`
- **THEN** the returned labels are `"SC"`, `"SI"`, `"TS0"` (if `y_true=0`) or `"TS1"` (if `y_true=1`), and `"Empty"` respectively
- **AND** no legacy labels (`"One_Correct"`, `"one_correct"`, `"Two_Set"`, `"two_class"`, `"No_Set"`) are ever returned

#### Scenario: Categorize outcomes on multiclass classification
- **WHEN** `classify_prediction_set(pset, y_true, n_classes=4)` is called with `y_true=2` for each of: `pset=[2]`, `pset=[1]`, `pset=[1,2]`, `pset=[0,1,3]`, `pset=[]`
- **THEN** the returned labels are `"SC"`, `"SI"`, `"MC"`, `"MU"`, `"Empty"` respectively

#### Scenario: Compute outcome statistics using the canonical taxonomy
- **WHEN** outcome statistics are computed (counts, proportions) via any public API in `conformalpy.outcomes` or any plotting helper
- **THEN** keys in the returned dict or DataFrame column use exclusively the canonical taxonomy keys
- **AND** `SC + SI + TS0 + TS1 + Empty` (binary) or `SC + SI + MC + MU + Empty` (multiclass) proportions sum to 1.0 (within floating-point tolerance) over a full dataset

### Requirement: Analyze SI Errors
The system SHALL provide detailed analysis of singleton incorrect (`SI`) predictions using the canonical taxonomy.

#### Scenario: Perform SI error analysis
- **WHEN** prediction sets, true labels, and predicted labels are provided to the SI-error analysis API
- **THEN** `SI` samples are broken down by predicted class using the canonical `SI` key
- **AND** the returned breakdown uses the canonical taxonomy consistently

### Requirement: Generate Confusion Matrices
The system SHALL provide confusion matrix analysis for singleton predictions (`SC` and `SI`).

#### Scenario: Compute singleton confusion matrix
- **WHEN** prediction sets and true labels are provided
- **THEN** a confusion matrix restricted to samples with outcome `SC` or `SI` is computed
- **AND** the breakdown of `SC` vs `SI` per true class uses canonical taxonomy keys
- **AND** the helper is usable by `plot_singleton_confusion_matrix` in `conformalpy.plots`

## ADDED Requirements

### Requirement: Single source of truth for taxonomy constants
The system SHALL define the canonical taxonomy constants (`OUTCOME_COLORS`, `OUTCOME_COLORS_BY_CLASS`, `OUTCOME_LABELS`, `OUTCOME_LABELS_SHORT`, `CLASS_HATCH_PATTERNS`, `BINARY_KEYS`, `MULTICLASS_KEYS`) in exactly one module (`conformalpy.plots._outcomes_taxonomy`). Any other module accessing these constants SHALL import them from this location. A test SHALL fail if a divergent copy of any of these constants exists elsewhere in the codebase.

#### Scenario: Taxonomy single source of truth verified by test
- **WHEN** the test `tests/plots/test_outcomes_taxonomy.py::test_no_duplicate_palette_definitions` is executed
- **THEN** no module other than `conformalpy.plots._outcomes_taxonomy` defines a module-level constant named `OUTCOME_COLORS` or `DEFAULT_OUTCOME_COLORS` or similar
- **AND** the test asserts by AST-parsing the source of `conformalpy/fcod/**.py` and `conformalpy/plots/**.py`

#### Scenario: All canonical keys are covered by palette
- **WHEN** the taxonomy module is imported
- **THEN** `OUTCOME_COLORS` has exactly the 7 canonical keys `{"SC", "SI", "TS0", "TS1", "MC", "MU", "Empty"}`
- **AND** `OUTCOME_LABELS` has the same 7 keys with human-readable values

### Requirement: Legacy taxonomy translator for migration
The system SHALL provide `conformalpy.plots._legacy_taxonomy.to_canonical_outcome(legacy_label: str) -> str` that maps legacy labels (`"One_Correct"`, `"one_correct"`, `"Two_Set"`, `"two_class"`, `"No_Set"`, `"empty"`, etc.) to canonical keys, emitting a `DeprecationWarning` on each call. This helper exists only during the 0.4.x series to support users migrating scripts that depended on returned DataFrames with legacy labels.

#### Scenario: Translate legacy label
- **WHEN** `to_canonical_outcome("One_Correct")` is called
- **THEN** the return value is `"SC"`
- **AND** a `DeprecationWarning` with a migration message is emitted

#### Scenario: Unknown legacy label raises
- **WHEN** `to_canonical_outcome("SomeInvalid")` is called
- **THEN** a `ValueError` is raised listing all supported legacy-to-canonical mappings
