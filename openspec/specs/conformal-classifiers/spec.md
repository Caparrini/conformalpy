# conformal-classifiers Specification

## Purpose
TBD - created by archiving change classifier-ecosystem-specs. Update Purpose after archive.
## Requirements
### Requirement: Initialize Conformal Classifier
The system SHALL allow initialization of conformal classifiers with a base model, significance level, and nonconformity function.

#### Scenario: Initialize with valid parameters
- **WHEN** a fitted classifier, alpha between 0 and 1, and nonconformity function are provided
- **THEN** a conformal classifier instance is created
- **AND** the model, alpha, and nonconformity function are stored
- **AND** mondrian and verbose options can be configured

#### Scenario: Initialize with default nonconformity function
- **WHEN** no nonconformity function is provided
- **THEN** a default nonconformity function is used
- **AND** the classifier is properly initialized

### Requirement: Calibrate Conformal Classifier
The system SHALL calibrate conformal classifiers using a held-out calibration dataset to determine nonconformity thresholds.

#### Scenario: Calibrate with calibration data
- **WHEN** calibration features and labels are provided to an initialized classifier
- **THEN** nonconformity scores are computed for calibration data
- **AND** the quantile threshold qhat is calculated based on alpha
- **AND** the classifier is marked as calibrated

#### Scenario: Calibrate without fitted model
- **WHEN** calibration is attempted on a classifier without a fitted base model
- **THEN** an appropriate error is raised

### Requirement: Predict with Conformal Classifier
The system SHALL generate prediction sets that contain the true label with probability 1-alpha.

#### Scenario: Predict on calibrated classifier
- **WHEN** new features are provided to a calibrated classifier
- **THEN** prediction probabilities are computed
- **AND** nonconformity scores are calculated for all classes
- **AND** prediction sets containing classes below the threshold are returned
- **AND** coverage guarantee of 1-alpha is maintained

#### Scenario: Predict on uncalibrated classifier
- **WHEN** prediction is attempted on an uncalibrated classifier
- **THEN** a ValueError is raised indicating calibration is required

### Requirement: Support Multiple Classifier Variants
The system SHALL provide different conformal classifier implementations with varying computational and statistical properties.

#### Scenario: Use CV+ classifier
- **WHEN** CVPlusClassifier is used
- **THEN** cross-validation-based calibration is performed
- **AND** improved efficiency over split conformal is achieved

#### Scenario: Use Jackknife+ classifier
- **WHEN** JackknifePlusClassifier is used
- **THEN** leave-one-out calibration is performed
- **AND** prediction sets are computed using jackknife variance estimates

#### Scenario: Use Mondrian conformal prediction
- **WHEN** mondrian=True is set
- **THEN** class-conditional coverage is provided
- **AND** separate quantiles are computed for each class

