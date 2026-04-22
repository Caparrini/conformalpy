# nonconformity-measures Specification

## Purpose
TBD - created by archiving change classifier-ecosystem-specs. Update Purpose after archive.
## Requirements
### Requirement: Compute LAC Nonconformity Scores
The system SHALL compute Least Ambiguous noncomformity scores for classification.

#### Scenario: Compute LAC scores
- **WHEN** true labels and predicted probabilities are provided
- **THEN** LAC scores are calculated as 1 - predicted probability of true class
- **AND** scores are returned as array

### Requirement: Compute APS Nonconformity Scores
The system SHALL compute Adaptive Prediction Sets nonconformity scores.

#### Scenario: Compute APS scores
- **WHEN** true labels and predicted probabilities are provided
- **THEN** APS scores are calculated using randomized prediction sets
- **AND** scores reflect the size of adaptive prediction sets

### Requirement: Validate Nonconformity Function Inputs
The system SHALL validate inputs to nonconformity score functions.

#### Scenario: Valid inputs provided
- **WHEN** y_true and y_prob have correct shapes and values
- **THEN** validation passes
- **AND** processed arrays are returned

#### Scenario: Invalid probability matrix shape
- **WHEN** y_prob is not 2D
- **THEN** ValueError is raised with descriptive message

#### Scenario: Label out of range
- **WHEN** y_true contains labels outside valid class range
- **THEN** ValueError is raised

