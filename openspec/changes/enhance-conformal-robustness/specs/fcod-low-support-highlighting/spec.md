## ADDED Requirements

### Requirement: Automatic low-support region highlighting
The system SHALL automatically highlight regions in FCOD plots where data support is insufficient for reliable estimation.

#### Scenario: Default low-support highlighting
- **WHEN** user creates an FCOD plot
- **THEN** the system SHALL automatically detect regions with low sample support
- **AND** these regions SHALL be highlighted with a distinct visual style

#### Scenario: Configurable support threshold
- **WHEN** user sets `min_support_threshold=20`
- **THEN** the system SHALL consider regions with fewer than 20 effective samples as low-support
- **AND** only these regions SHALL receive low-support highlighting

#### Scenario: Custom highlighting style
- **WHEN** user provides custom highlighting parameters
- **THEN** the system SHALL apply the specified visual style to low-support regions
- **AND** the highlighting SHALL be clearly visible but not obscure data