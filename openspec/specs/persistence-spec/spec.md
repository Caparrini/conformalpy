# persistence-spec Specification

## Purpose
TBD - created by archiving change align-repo-with-specs. Update Purpose after archive.
## Requirements
### Requirement: Save Conformal Model
The system SHALL allow saving calibrated conformal models to disk using pickle serialization.

#### Scenario: Successful save of calibrated model
- **WHEN** a calibrated conformal model is provided with a valid filepath
- **THEN** the model is saved to the specified file using pickle
- **AND** parent directories are created if they do not exist
- **AND** the saved file can be loaded back successfully

#### Scenario: Save with None model
- **WHEN** None is passed as the model parameter
- **THEN** a ValueError is raised with message "Cannot save None model."

#### Scenario: Save uncalibrated model
- **WHEN** a model without calibration attributes (qhat_, _qhat, or model_) is saved
- **THEN** a UserWarning is issued indicating the model may not be calibrated
- **AND** the model is still saved to disk

### Requirement: Load Conformal Model
The system SHALL allow loading calibrated conformal models from disk using pickle deserialization.

#### Scenario: Successful load of existing model
- **WHEN** a valid model file exists at the specified filepath
- **THEN** the model is loaded from the file
- **AND** the loaded model object is returned
- **AND** calibration state is preserved in the loaded model

#### Scenario: Load non-existent file
- **WHEN** the specified filepath does not exist
- **THEN** a FileNotFoundError is raised with appropriate message

