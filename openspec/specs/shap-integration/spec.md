# shap-integration Specification

## Purpose
TBD - created by archiving change complete-specs-coverage. Update Purpose after archive.
## Requirements
### Requirement: Plot SHAP Dependence
The system SHALL provide SHAP dependence plots with class coloring.

#### Scenario: Plot numeric feature dependence
- **WHEN** SHAP values and feature data are provided
- **THEN** dependence plots colored by predicted class are generated
- **AND** feature effects on predictions are visualized

#### Scenario: Plot categorical feature dependence
- **WHEN** SHAP values and categorical features are provided
- **THEN** appropriate plots for categorical variables are created
- **AND** class-specific effects are shown

### Requirement: Create Dependence Grids
The system SHALL provide utilities for creating grids of dependence plots.

#### Scenario: Make dependence grid
- **WHEN** SHAP values and feature list are provided
- **THEN** a grid of dependence plots is created
- **AND** multiple features can be visualized simultaneously

### Requirement: Plot Signed Importance
The system SHALL provide plots for signed SHAP importance.

#### Scenario: Plot importance by class
- **WHEN** SHAP values are provided
- **THEN** signed importance plots colored by class are generated
- **AND** positive/negative contributions are distinguished

