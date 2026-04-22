# utilities Specification

## Purpose
TBD - created by archiving change complete-specs-coverage. Update Purpose after archive.
## Requirements
### Requirement: Check Class Balance
The system SHALL provide utilities for inspecting class distribution in datasets.

#### Scenario: Check class balance
- **WHEN** a DataFrame and target column are provided
- **THEN** class proportions are computed and printed
- **AND** normalized value counts are returned

#### Scenario: Check balance with custom name
- **WHEN** a dataset name is provided
- **THEN** the name is included in the output
- **AND** clear labeling of the dataset is provided

