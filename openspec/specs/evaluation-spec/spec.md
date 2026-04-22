# evaluation-spec Specification

## Purpose
TBD - created by archiving change align-repo-with-specs. Update Purpose after archive.
## Requirements
### Requirement: Compute Coverage Score
The system SHALL compute the coverage score as the fraction of true labels contained in prediction sets.

#### Scenario: Compute coverage for valid inputs
- **WHEN** prediction sets and true labels are provided
- **THEN** the coverage score is calculated as (number of covered samples) / (total samples)
- **AND** a float between 0.0 and 1.0 is returned

### Requirement: Compute Average Set Size
The system SHALL compute the average size of prediction sets.

#### Scenario: Compute average set size
- **WHEN** prediction sets are provided
- **THEN** the average set size is calculated as mean of individual set sizes
- **AND** a float value is returned

### Requirement: Perform Statistical Tests
The system SHALL perform Kolmogorov-Smirnov tests to check for discrimination in prediction sets.

#### Scenario: Compute KS statistic
- **WHEN** prediction sets and sensitive attribute are provided
- **THEN** the KS statistic is computed comparing set sizes between groups
- **AND** a float value between 0 and 1 is returned

