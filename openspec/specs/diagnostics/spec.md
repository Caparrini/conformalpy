# diagnostics Specification

## Purpose
TBD - created by archiving change complete-specs-coverage. Update Purpose after archive.
## Requirements
### Requirement: Test Exchangeability Assumption
The system SHALL provide tools to test the exchangeability assumption in conformal prediction.

#### Scenario: Perform exchangeability test
- **WHEN** prediction sets and true labels are provided
- **THEN** a martingale-based test is performed
- **AND** p-values indicating exchangeability violation are computed

#### Scenario: Use power martingale
- **WHEN** PowerMartingale is initialized with epsilon
- **THEN** fixed-epsilon testing is performed
- **AND** online exchangeability monitoring is enabled

### Requirement: Compute Conformal P-Values
The system SHALL compute p-values for conformal predictions.

#### Scenario: Compute p-values from prediction sets
- **WHEN** prediction sets and true labels are provided
- **THEN** p-values are computed for each sample
- **AND** p-values can be used for exchangeability testing

