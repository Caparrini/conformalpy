## Why

The conformalpy repository currently lacks formal specifications for its core functionality, making it difficult to ensure consistency, maintainability, and proper implementation of conformal prediction methods. Aligning the repo with specs will create clear, testable requirements for key capabilities.

## What Changes

- Create OpenSpec specifications for core modules (persistence, evaluation, etc.)
- Ensure existing code aligns with these specifications
- Establish a foundation for future development and verification

## Capabilities

### New Capabilities
- `persistence-spec`: Specification for model saving and loading functionality
- `evaluation-spec`: Specification for classification and regression metrics
- `conformal-classifier-spec`: Specification for conformal classification methods

### Modified Capabilities
<!-- No existing specs to modify -->

## Impact

- `conformalpy/persistence.py`: Will be validated against persistence-spec
- `conformalpy/evaluation/`: Metrics modules will align with evaluation-spec
- `conformalpy/classifier/`: Conformal classifiers will follow conformal-classifier-spec
- No breaking changes to public APIs