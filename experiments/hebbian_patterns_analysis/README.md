# Hebbian Synapse Pattern Analysis

**Experiment Date**: 1761883001.380873
**Model**: BDH (6 layers, 256 dims, 4 heads)
**Checkpoint**: Step 1000

## Summary

Analyzed Hebbian activation patterns (xy_sparse) across 10 validation batches.

### Key Findings

1. **Strongest Layer**: Layer 1
   - Maximum activation: 81.2043

2. **Activation Distribution**:
   - Overall mean: 0.0159
   - Overall max: 89.8967

3. **Strong Activation Ratio**:
   - Percentage of activations > P99: 1.000%

## Per-Layer Statistics

| Layer | Avg Max | Avg Mean | Avg P99 | Strong % |
|-------|---------|----------|---------|----------|
| 0 | 70.6009 | 0.0153 | 0.2998 | 1.000% |
| 1 | 81.2043 | 0.0177 | 0.3679 | 1.000% |
| 2 | 70.5442 | 0.0171 | 0.3836 | 1.000% |
| 3 | 57.2095 | 0.0159 | 0.3698 | 1.000% |
| 4 | 47.8520 | 0.0150 | 0.3565 | 1.000% |
| 5 | 42.8427 | 0.0146 | 0.3541 | 1.000% |

## Interpretation

### What Do Strong Hebbian Activations Represent?

Strong Hebbian products (xy_sparse > P99) indicate:
1. **Co-activation**: Both pre-synaptic (x) and post-synaptic (y) neurons firing together
2. **Synaptic Strengthening**: Hebbian learning reinforcing these connections
3. **Pattern Recognition**: The model identifying important patterns

### Layer-Specific Behavior

**Early Layers** (0-2):
- Feature detection patterns
- Syntactic structures

**Middle Layers** (3-4):
- Semantic composition
- Pattern combinations

**Late Layers** (5):
- Task-specific outputs
- Contextual refinement

### Next Steps

1. **Decode Patterns**: Identify which input tokens trigger strong activations
2. **Cluster Analysis**: Group patterns by type (syntactic, semantic, sequential)
3. **Temporal Analysis**: Track pattern evolution during training

## Files Generated

- `hebbian_patterns.json` - Activation statistics
- `hebbian_patterns_analysis.png` - Visualizations
- `HEBBIAN_ANALYSIS.md` - This report

---

**Status**: Experiment 1 Complete ✓
**Next**: Experiment 2 - Reasoning vs Memorization Test
