# mlflow-integration Specification

## Purpose
TBD - created by archiving change complete-specs-coverage. Update Purpose after archive.
## Requirements
### Requirement: Provide MLflow Integration
The system SHALL provide callbacks for MLflow experiment tracking.

#### Scenario: Create MLflow callback
- **WHEN** ConformalMLflowCallback is initialized
- **THEN** a callback for logging conformal prediction metrics is created
- **AND** calibration and prediction events are tracked

#### Scenario: Log calibration metrics
- **WHEN** calibration completes with callback attached
- **THEN** calibration metrics are logged to MLflow
- **AND** qhat values and coverage statistics are recorded

#### Scenario: Log prediction metrics
- **WHEN** prediction completes with callback attached
- **THEN** prediction metrics are logged to MLflow
- **AND** set sizes and coverage are tracked

### Requirement: Check Integration Availability
The system SHALL provide utilities to check if integrations are available.

#### Scenario: Check MLflow availability
- **WHEN** MLFLOW_AVAILABLE is checked
- **THEN** True is returned if MLflow is installed
- **AND** False is returned otherwise

