# deep-learning-wrappers Specification

## Purpose
TBD - created by archiving change complete-specs-coverage. Update Purpose after archive.
## Requirements
### Requirement: Wrap PyTorch Models
The system SHALL provide wrappers to use PyTorch models with conformal prediction.

#### Scenario: Wrap PyTorch classifier
- **WHEN** a PyTorch classifier model is provided
- **THEN** a TorchClassifierWrapper is created
- **AND** the wrapper implements predict_proba method

#### Scenario: Wrap PyTorch regressor
- **WHEN** a PyTorch regressor model is provided
- **THEN** a TorchRegressorWrapper is created
- **AND** the wrapper implements predict method

### Requirement: Wrap Keras Models
The system SHALL provide wrappers to use Keras/TensorFlow models with conformal prediction.

#### Scenario: Wrap Keras classifier
- **WHEN** a Keras classifier model is provided
- **THEN** a KerasClassifierWrapper is created
- **AND** the wrapper implements predict_proba method

#### Scenario: Wrap Keras regressor
- **WHEN** a Keras regressor model is provided
- **THEN** a KerasRegressorWrapper is created
- **AND** the wrapper implements predict method

### Requirement: Check Deep Learning Dependencies
The system SHALL provide utilities to check availability of deep learning frameworks.

#### Scenario: Check PyTorch availability
- **WHEN** is_torch_available is called
- **THEN** True is returned if PyTorch is installed and importable
- **AND** False is returned otherwise

#### Scenario: Check Keras availability
- **WHEN** is_keras_available is called
- **THEN** True is returned if Keras/TensorFlow is installed and importable
- **AND** False is returned otherwise

