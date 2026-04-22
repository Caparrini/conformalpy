# explainability Specification

## Purpose
TBD - created by archiving change complete-specs-coverage. Update Purpose after archive.
## Requirements
### Requirement: Create Conformal P-Value Function
The system SHALL provide a wrapper to expose conformal classifier p-value computation for SHAP explainability.

#### Scenario: Initialize p-value function wrapper
- **WHEN** a calibrated conformal classifier and feature names are provided
- **THEN** a callable p-value function is created
- **AND** the function can be used with SHAP KernelExplainer

#### Scenario: Compute p-values for explanation
- **WHEN** the wrapper function is called with input data
- **THEN** p-values for all classes are computed and returned
- **AND** the output is suitable for SHAP value computation

### Requirement: Compute SHAP Values for Conformal Predictions
The system SHALL compute SHAP values for conformal prediction p-values.

#### Scenario: Explain conformal predictions
- **WHEN** a conformal p-value function and background data are provided
- **THEN** SHAP values are computed for each class's p-values
- **AND** margin and confidence explanations are derived

