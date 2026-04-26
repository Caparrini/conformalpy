## Context

The conformal prediction library is used in production environments for critical applications like P2P lending risk assessment. Current implementations are robust but could benefit from improved user awareness, scalability, and numerical stability. This design addresses three key areas identified through code analysis and user feedback.

## Goals / Non-Goals

**Goals:**
- Improve FCOD plot interpretation quality through better visualization of data support
- Enable processing of larger datasets with memory-efficient kernel smoothing
- Enhance quantile computation robustness and user feedback
- Maintain backward compatibility and existing API contracts
- Follow scikit-learn design patterns and conventions

**Non-Goals:**
- Major API redesign or breaking changes
- GPU acceleration (out of scope for this change)
- Real-time processing optimizations
- New conformal prediction algorithms

## Decisions

### FCOD Smoothing Indicators
**Decision**: Add semi-transparent overlay regions to FCOD plots indicating where uniform distribution fallback is used.
**Rationale**: Visual indicators are more immediately apparent than tooltips alone. Semi-transparent overlays preserve the underlying data while clearly marking unreliable regions.
**Alternatives Considered**: 
- Hatch patterns (too visually distracting)
- Color intensity variation (less clear)
- Separate subplot (takes too much space)

### Memory-Efficient Kernel Smoothing
**Decision**: Implement chunked processing with configurable chunk sizes based on available memory.
**Rationale**: Chunked processing provides a balance between memory efficiency and computational overhead. Configurable chunks allow adaptation to different environments.
**Alternatives Considered**:
- Pure sparse matrices (not always applicable)
- Approximate methods (loss of accuracy)
- Memory-mapped arrays (complexity overhead)

### Adaptive Quantile Estimation
**Decision**: Use Bayesian credible intervals for small groups (<10 samples) with clear logging.
**Rationale**: Bayesian approach provides more stable estimates for very small groups while maintaining theoretical coverage guarantees. Clear logging ensures users are aware when adaptive methods are used.
**Alternatives Considered**:
- Simple averaging (less statistically sound)
- Fixed minimum group sizes (too restrictive)
- No special handling (current approach)

## Risks / Trade-offs

### FCOD Visual Complexity
**[Risk]**: Additional visual elements could make plots more complex and harder to interpret.
**Mitigation**: Make all new visual indicators optional with sensible defaults. Provide clear documentation and examples showing when to use each feature.

### Chunked Processing Overhead
**[Risk]**: Chunked processing could introduce computational overhead for moderate-sized datasets.
**Mitigation**: Implement automatic chunk size selection with fallback to original method for small datasets. Add performance benchmarks to ensure no regression.

### Bayesian Quantile Complexity
**[Risk]**: Bayesian methods add implementation complexity and potential dependency requirements.
**Mitigation**: Use lightweight Bayesian methods that don't require additional dependencies. Provide clear documentation about when and why adaptive methods are used.

### Backward Compatibility
**[Risk]**: New features could affect existing code behavior.
**Mitigation**: Make all new features opt-in with backward-compatible defaults. Maintain existing API contracts exactly.

## Migration Plan

1. **Implementation Phase**: 
   - Implement features as optional parameters with defaults preserving current behavior
   - Add comprehensive tests for new functionality
   - Update documentation with examples and best practices

2. **Testing Phase**:
   - Run existing test suite to ensure no regressions
   - Add integration tests for new features
   - Performance benchmarking for memory and speed

3. **Rollout Phase**:
   - Release as minor version update (backward compatible)
   - Update changelog with clear feature descriptions
   - Provide migration guide for users wanting to adopt new features

4. **Monitoring Phase**:
   - Track usage metrics for new features
   - Gather user feedback on interpretation improvements
   - Monitor performance in production environments

## Open Questions

1. **Default Thresholds**: What should be the default threshold for "low support" warnings? (Current thinking: 20 samples per bin)
2. **Memory Limits**: Should memory limits be absolute (MB) or relative (percentage of available)?
3. **Visual Style**: Should we use color, pattern, or both for fallback region indicators?
4. **Logging Level**: What logging level should be used for adaptive quantile warnings? (INFO vs WARNING)