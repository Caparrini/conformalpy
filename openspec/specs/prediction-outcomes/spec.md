# prediction-outcomes Specification

## Purpose
TBD - created by archiving change complete-specs-coverage. Update Purpose after archive.
## Requirements
### Requirement: Categorize Prediction Outcomes
The system SHALL categorize prediction sets into interpretable outcomes.

#### Scenario: Categorize outcomes
- **WHEN** prediction sets and true labels are provided
- **THEN** each sample is assigned to an outcome category
- **AND** categories include correct/incorrect singletons, multiples, empties

#### Scenario: Compute outcome statistics
- **WHEN** outcome categorizations are provided
- **THEN** counts and proportions for each outcome are computed
- **AND** comprehensive outcome summary is generated

### Requirement: Analyze SI Errors
The system SHALL provide detailed analysis of singleton incorrect predictions.

#### Scenario: Perform SI error analysis
- **WHEN** prediction sets and true labels are provided
- **THEN** SI errors are broken down by predicted class
- **AND** detailed error patterns are identified

### Requirement: Generate Confusion Matrices
The system SHALL provide confusion matrix analysis for singleton predictions.

#### Scenario: Compute singleton confusion matrix
- **WHEN** prediction sets and true labels are provided
- **THEN** a confusion matrix for singleton predictions is computed
- **AND** classification accuracy of singletons is analyzed

