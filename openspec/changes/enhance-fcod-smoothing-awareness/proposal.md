## Why

Enhance user awareness and interpretation quality of FCOD smoothing behavior, particularly in regions with sparse data. The current implementation uses uniform distribution fallback for zero-mass bins, but users may not be visually aware of which regions rely on this fallback versus real data patterns. This is critical for applications like P2P lending risk assessment where interpretation errors could have financial consequences.

## What Changes

- Add visual indicators to FCOD plots showing which regions use fallback uniform distribution
- Enhance plot tooltips to display sample counts and support levels at each grid point
- Add automatic low-support region highlighting with configurable thresholds
- Improve documentation with practical guidance on interpreting sparse regions

## Capabilities

### New Capabilities
- `fcod-smoothing-indicators`: Visual indicators for FCOD smoothing fallback regions
- `fcod-tooltips`: Interactive tooltips showing sample counts and support information
- `fcod-low-support-highlighting`: Automatic highlighting of regions with insufficient data

### Modified Capabilities
- `fcod-plots`: Enhanced with new visualization features for better data support awareness

## Impact

- **Visualization**: FCOD plots will have additional visual elements indicating data support
- **User Experience**: Improved interpretation guidance through tooltips and highlighting
- **Documentation**: Enhanced examples showing how to interpret sparse regions
- **API**: New optional parameters for controlling indicator visibility and thresholds