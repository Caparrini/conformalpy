## ADDED Requirements

### Requirement: Memory usage estimation and warning system
The system SHALL provide memory usage estimation and warnings for FCOD computation.

#### Scenario: Automatic memory estimation
- **WHEN** user initiates FCOD computation
- **THEN** the system SHALL estimate required memory based on dataset size and parameters
- **AND** the estimate SHALL be logged at DEBUG level

#### Scenario: Memory warning threshold
- **WHEN** estimated memory exceeds `memory_warning_threshold`
- **THEN** the system SHALL issue a WARNING level log message
- **AND** the warning SHALL include estimated memory usage and suggested actions

#### Scenario: Memory error prevention
- **WHEN** estimated memory exceeds `memory_error_threshold`
- **THEN** the system SHALL raise a MemoryError before computation begins
- **AND** the error message SHALL suggest reducing dataset size or parameters