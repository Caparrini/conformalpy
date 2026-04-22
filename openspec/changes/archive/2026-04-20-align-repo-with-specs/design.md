## Context

The conformalpy codebase implements conformal prediction methods but lacks formal specifications. This design focuses on creating OpenSpec specifications for core capabilities to establish clear requirements and enable better verification.

## Goals / Non-Goals

**Goals:**
- Create comprehensive specs for persistence, evaluation, and conformal classification
- Ensure specs accurately reflect current functionality
- Establish a foundation for future changes and verification

**Non-Goals:**
- Implement new features or modify existing code
- Create specs for all modules (focus on core capabilities)
- Define implementation details beyond requirements

## Decisions

### Decision 1: Spec Scope
**Choice:** Create specs for three core capabilities (persistence, evaluation, conformal-classifier) as outlined in the proposal.
**Rationale:** These represent the most critical and widely-used functionality. Starting small allows for focused effort while establishing the pattern.
**Alternatives:** Create specs for all modules (too broad), or just one (insufficient foundation).

### Decision 2: Spec Format
**Choice:** Use OpenSpec's standard requirement/scenario format with WHEN/THEN/AND structure.
**Rationale:** This format makes requirements testable and clear. It's the established pattern in the project.
**Alternatives:** Free-form documentation (less structured), or custom format (inconsistent with project standards).

## Risks / Trade-offs

- **Risk:** Specs may not perfectly match existing code → **Mitigation:** Review code during spec creation and note discrepancies for future fixes
- **Risk:** Over-specification of implementation details → **Mitigation:** Focus on behavioral requirements, not internal implementation
- **Trade-off:** Time spent on specs vs. immediate code changes → **Benefit:** Long-term maintainability and verification capability