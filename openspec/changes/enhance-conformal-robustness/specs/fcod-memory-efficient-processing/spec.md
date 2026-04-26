## ADDED Requirements

### Requirement: Chunked processing for large datasets
The system SHALL implement chunked processing for FCOD kernel smoothing to reduce peak memory usage.

#### Scenario: Automatic chunked processing
- **WHEN** dataset size exceeds memory threshold
- **THEN** the system SHALL automatically use chunked processing
- **AND** memory usage SHALL be reduced compared to non-chunked approach

#### Scenario: Configurable chunk size
- **WHEN** user specifies `chunk_size=10000`
- **THEN** the system SHALL process data in chunks of 10,000 samples
- **AND** the final result SHALL be identical to non-chunked processing

#### Scenario: Fallback to original method
- **WHEN** dataset is small (<10,000 samples)
- **THEN** the system SHALL use original non-chunked method
- **AND** processing time SHALL not increase significantly