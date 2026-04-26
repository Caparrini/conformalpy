## ADDED Requirements

### Requirement: Interactive tooltips with sample counts and support information
The system SHALL provide interactive tooltips on FCOD plots showing detailed information about data support at each grid point.

#### Scenario: Default tooltip display
- **WHEN** user hovers over any point on an FCOD plot
- **THEN** the system SHALL display a tooltip showing:
  - Effective sample count at that grid point
  - Proportion of each outcome type
  - Whether the region uses fallback estimation

#### Scenario: Custom tooltip formatting
- **WHEN** user provides a custom tooltip formatter function
- **THEN** the system SHALL use the custom function to generate tooltip content
- **AND** the tooltip SHALL include all required information in user-specified format

#### Scenario: Tooltip disable option
- **WHEN** user sets `show_tooltips=False`
- **THEN** the system SHALL NOT display interactive tooltips
- **AND** the plot behavior SHALL match current version