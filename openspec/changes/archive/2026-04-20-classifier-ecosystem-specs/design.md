## Context

The classifier ecosystem in conformalpy includes multiple conformal prediction algorithms (split conformal, CV+, jackknife+, etc.) along with their supporting infrastructure. This design focuses on creating specifications that cover the classifier implementations and their key dependencies.

## Goals / Non-Goals

**Goals:**
- Create specs for all major classifier variants and their common interfaces
- Document nonconformity measures used by classifiers
- Specify the array backend abstraction layer
- Include logging utilities used throughout the ecosystem

**Non-Goals:**
- Create specs for evaluation, plotting, or other peripheral modules
- Document every utility function in detail
- Define implementation internals beyond behavioral requirements

## Decisions

### Decision 1: Scope of Classifier Specs
**Choice:** Create a single "conformal-classifiers" spec that covers the common interface and key variants (split, CV+, jackknife+).
**Rationale:** These share a common base class and similar APIs, making a unified spec more maintainable than separate specs for each.
**Alternatives:** Individual specs for each classifier type (would be more granular but harder to maintain).

### Decision 2: Nonconformity Measures
**Choice:** Create "nonconformity-measures" spec covering the main nonconformity functions (APS, hinge, LAC, etc.).
**Rationale:** These are core to conformal prediction and used across classifiers.
**Alternatives:** Include nonconformity specs within classifier specs (would create duplication).

### Decision 3: Backend Abstraction
**Choice:** Create "array-backend" spec for the NumPy/CuPy abstraction layer.
**Rationale:** This is a critical dependency that affects performance and GPU support.
**Alternatives:** Skip backend specs (but this is fundamental infrastructure).

## Risks / Trade-offs

- **Risk:** Broad scope may lead to large, complex specs → **Mitigation:** Keep specs focused on behavioral requirements, not implementation details
- **Risk:** Dependencies between specs may create circular references → **Mitigation:** Structure specs hierarchically with clear interfaces
- **Trade-off:** Depth vs breadth → **Benefit:** Comprehensive coverage of classifier ecosystem provides strong foundation