# risk-control Specification

## Purpose
TBD - created by archiving change complete-specs-coverage. Update Purpose after archive.
## Requirements
### Requirement: Control Expected Loss
The system SHALL provide conformal risk control for arbitrary loss functions.

#### Scenario: Initialize risk controller
- **WHEN** a loss function and alpha are provided
- **THEN** a ConformalRiskController is created
- **AND** expected loss is controlled instead of coverage

#### Scenario: Calibrate risk controller
- **WHEN** calibration data is provided
- **THEN** the controller is calibrated for the specified loss
- **AND** prediction sets minimize expected loss

### Requirement: Support Multiple Loss Functions
The system SHALL provide predefined loss functions for common metrics.

#### Scenario: Use FNR loss
- **WHEN** fnr_loss is used
- **THEN** false negative rate is controlled
- **AND** prediction sets are adjusted to minimize FNR

#### Scenario: Use precision loss
- **WHEN** precision_loss is used
- **THEN** precision is optimized
- **AND** prediction sets balance precision and coverage

### Requirement: Support Multi-label Risk Control
The system SHALL provide risk control for multi-label classification.

#### Scenario: Use multi-label classifier
- **WHEN** MultiLabelConformalClassifier is initialized
- **THEN** multi-label risk control is enabled
- **AND** appropriate algorithms (CRC/RCPS/LTT) are selected based on loss monotonicity

