## ADDED Requirements

### Requirement: Adaptive quantile estimation for small groups
The system SHALL implement adaptive quantile estimation methods for calibration groups with insufficient samples.

#### Scenario: Bayesian credible intervals for small groups
- **WHEN** calibration group has 3-9 samples
- **THEN** the system SHALL use Bayesian credible intervals for quantile estimation
- **AND** the result SHALL provide better coverage than simple empirical quantiles

#### Scenario: Minimum sample fallback
- **WHEN** calibration group has fewer than 3 samples
- **THEN** the system SHALL use global quantile as fallback
- **AND** the system SHALL log a WARNING about insufficient group data

#### Scenario: Adaptive method logging
- **WHEN** adaptive quantile method is used
- **THEN** the system SHALL log which method was used and why
- **AND** the log SHALL include group size and method parameters