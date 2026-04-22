# conformal-classifier-spec Specification

## Purpose
TBD - created by archiving change align-repo-with-specs. Update Purpose after archive.
## Requirements
### Requirement: Initialize Conformal Classifier
The system SHALL allow initialization of a conformal classifier with a base model and significance level.

#### Scenario: Initialize with valid parameters
- **WHEN** a fitted classifier and alpha between 0 and 1 are provided
- **THEN** a ConformalClassifier instance is created
- **AND** the model and alpha are stored

### Requirement: Calibrate Conformal Classifier
The system SHALL calibrate the classifier using a calibration dataset to determine nonconformity thresholds.

#### Scenario: Calibrate with calibration data
- **WHEN** calibration features and labels are provided
- **THEN** nonconformity scores are computed for calibration data
- **AND** the quantile threshold qhat_ is calculated based on alpha
- **AND** the classifier is marked as calibrated

### Requirement: Predict with Conformal Classifier
The system SHALL generate prediction sets that contain the true label with probability 1-alpha.

#### Scenario: Predict on new data
- **WHEN** new features are provided to a calibrated classifier
- **THEN** prediction probabilities are computed
- **AND** nonconformity scores are calculated for all classes
- **AND** a prediction set containing classes below the threshold is returned

