# conformal-regression Specification

## Purpose
TBD - created by archiving change complete-specs-coverage. Update Purpose after archive.
## Requirements
### Requirement: Provide Conformal Regression Algorithms
The system SHALL provide multiple conformal regression algorithms for prediction intervals.

#### Scenario: Use split conformal regression
- **WHEN** ConformalRegressor is initialized with a base regressor
- **THEN** a conformal regressor with fixed-width intervals is created
- **AND** calibration produces symmetric prediction intervals

#### Scenario: Use CQR for adaptive intervals
- **WHEN** CQR is initialized with quantile regressors
- **THEN** conformalized quantile regression is performed
- **AND** adaptive prediction intervals are produced

#### Scenario: Use jackknife+ regression
- **WHEN** JackknifePlusRegressor is used
- **THEN** leave-one-out conformal prediction is performed
- **AND** improved efficiency is achieved

### Requirement: Calibrate Regression Models
The system SHALL calibrate conformal regressors using calibration data.

#### Scenario: Calibrate conformal regressor
- **WHEN** calibration features and targets are provided
- **THEN** nonconformity scores are computed
- **AND** prediction intervals are calibrated for coverage guarantee

### Requirement: Predict with Coverage Guarantees
The system SHALL generate prediction intervals with finite-sample coverage guarantees.

#### Scenario: Predict intervals
- **WHEN** new features are provided to calibrated regressor
- **THEN** prediction intervals are computed
- **AND** intervals contain true value with probability 1-alpha

