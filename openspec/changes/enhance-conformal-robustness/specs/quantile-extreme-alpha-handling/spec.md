## ADDED Requirements

### Requirement: Better handling of extreme alpha values
The system SHALL improve numerical precision and user feedback for extreme alpha values.

#### Scenario: Alpha value validation
- **WHEN** alpha is provided outside [0, 1] range
- **THEN** the system SHALL raise a ValueError with clear message
- **AND** the error SHALL suggest valid alpha range

#### Scenario: Numerical precision warnings
- **WHEN** alpha leads to quantile level very close to 0 or 1 (within 0.001)
- **THEN** the system SHALL log a WARNING about potential numerical instability
- **AND** the warning SHALL suggest alternative alpha values

#### Scenario: Automatic alpha adjustment
- **WHEN** alpha would result in quantile level outside [0.001, 0.999] range
- **THEN** the system SHALL automatically adjust alpha to nearest valid value
- **AND** the system SHALL log the adjustment made