## ADDED Requirements

### Requirement: Visual indicators for FCOD smoothing fallback regions
The system SHALL provide visual indicators on FCOD plots showing regions where uniform distribution fallback is used due to insufficient data.

#### Scenario: Default fallback region visualization
- **WHEN** user creates an FCOD plot with regions having zero calibration mass
- **THEN** the system SHALL display semi-transparent overlay regions indicating fallback areas
- **AND** the overlay SHALL use a distinct color that doesn't obscure underlying data

#### Scenario: Configurable fallback visualization
- **WHEN** user sets `show_fallback_indicators=False`
- **THEN** the system SHALL NOT display fallback region indicators
- **AND** the plot SHALL appear as it does in current version

#### Scenario: Threshold-based fallback detection
- **WHEN** user specifies `fallback_threshold=10`
- **THEN** the system SHALL consider regions with fewer than 10 effective samples as fallback regions
- **AND** these regions SHALL be marked with visual indicators