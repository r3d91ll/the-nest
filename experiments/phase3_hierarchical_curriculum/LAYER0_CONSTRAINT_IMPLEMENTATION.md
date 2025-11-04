# Layer 0 Constraint Implementation - Phase 3

**Date**: 2025-11-04
**Status**: ✅ Complete and tested

---

## Summary

Added configurable Layer 0 "brainstem" constraint to BDH model, enabling controlled experiments comparing constrained vs. unconstrained primitive learning.

## Implementation

### 1. Config Flag Added (bdh.py:19)

```python
@dataclasses.dataclass
class BDHConfig:
    n_layer: int = 6
    n_embd: int = 256
    dropout: float = 0.1
    n_head: int = 4
    mlp_internal_dim_multiplier: int = 128
    vocab_size: int = 256
    layer0_constraint_enabled: bool = True  # NEW: Layer 0: 256 center neurons (brainstem)
```

**Default**: `True` (constraint enabled by default)

### 2. Conditional Constraint (bdh.py:131)

```python
# Layer 0 Primitive Constraint: "Brainstem Architecture"
# Force all information through 256 center neurons at Layer 0
# See LAYER0_PRIMITIVE_CONSTRAINT.md for full rationale
if level == 0 and C.layer0_constraint_enabled:  # MODIFIED: Added config check
    # N = neurons per head (e.g., 8192 for 1024D×128 config)
    # Constrain to center 256 neurons (bullseye)
    center_start = (N - 256) // 2
    center_end = center_start + 256

    # Create mask: only center 256 neurons can activate
    mask = torch.zeros_like(x_sparse)
    mask[..., center_start:center_end] = 1.0
    x_sparse = x_sparse * mask
```

**Behavior**:
- `layer0_constraint_enabled=True`: Only center 256 neurons can activate at Layer 0
- `layer0_constraint_enabled=False`: All neurons available at Layer 0 (unconstrained)

## Neuron Range Calculation

### 6-Layer 256D Model (Default Phase 3)
```
Neurons per head: 8,192
Center 256 range: [3968, 4224)
Percentage: 3.12% of total neurons
```

### 16-Layer 1024D Model (Liberal Education)
```
Neurons per head: 8,192
Center 256 range: [3968, 4224)
Percentage: 3.12% of total neurons
```

**Insight**: Same absolute neuron range (256 center neurons) regardless of model size. The constraint is consistent across configurations.

## Usage in Training

### Constrained Model (Default)
```python
config = BDHConfig(
    n_layer=6,
    n_embd=256,
    n_head=4,
    mlp_internal_dim_multiplier=128,
    vocab_size=256,
    layer0_constraint_enabled=True  # CONSTRAINT ON
)
model = BDH(config)
```

### Unconstrained Control
```python
config = BDHConfig(
    n_layer=6,
    n_embd=256,
    n_head=4,
    mlp_internal_dim_multiplier=128,
    vocab_size=256,
    layer0_constraint_enabled=False  # CONSTRAINT OFF
)
model = BDH(config)
```

## Testing

### Test Results
```
✓ Config flag successfully added
✓ Default: True (constraint enabled)
✓ Toggle works: constraint can be enabled/disabled
✓ Both configurations run without errors
✓ Forward pass successful in both modes
```

**Test Script**: `/home/todd/olympus/models/BDH/test_layer0_constraint.py`

## Scientific Rigor

This implementation enables **controlled experiments** for Phase 3:

### Experiment A: Constrained (layer0_constraint_enabled=True)
- **Hypothesis**: Forcing information through 256 character primitives creates stronger compositional structure
- **Architecture**: Layer 0 bottleneck → hierarchical emergence in upper layers
- **Expected**: Better primitive-driven learning, clearer layer specialization

### Experiment B: Unconstrained Control (layer0_constraint_enabled=False)
- **Hypothesis**: Without primitive constraint, model learns differently
- **Architecture**: All layers have full neuron access
- **Expected**: Baseline for comparison, may show less hierarchical structure

### Comparison Metrics
- **Layer activation patterns**: Constrained should show tight Layer 0 cluster
- **Convergence speed**: Measure time to 90% convergence
- **Grokking behavior**: Does constraint induce different grokking dynamics?
- **Compositional structure**: Measure hierarchical emergence in upper layers

## Architectural Philosophy

This follows the **"Define Primitives First"** philosophy:

1. **Primitive defined**: Layer 0 constraint specification (`LAYER0_PRIMITIVE_CONSTRAINT.md`)
2. **Config flag added**: `layer0_constraint_enabled` in `BDHConfig`
3. **Constraint made conditional**: Toggle enables controlled experiments
4. **Testing verified**: Both modes work correctly

**No bypass**: If constraint is enabled, ALL information must flow through 256 center neurons. There is no way to circumvent this architectural primitive.

## Integration with Phase 3

Phase 3 training script will use **constrained by default**:

```python
# phase3_hierarchical_curriculum/train.py
config = BDHConfig(
    n_layer=6,
    n_embd=256,
    n_head=4,
    mlp_internal_dim_multiplier=128,
    vocab_size=256,
    layer0_constraint_enabled=True,  # Constrained for Phase 3
    dropout=0.1
)
```

**Optional**: Can launch parallel unconstrained control for comparison.

## Related Documents

- **`LAYER0_PRIMITIVE_CONSTRAINT.md`** - Full rationale for brainstem architecture
- **`bdh.py`** - Model implementation with constraint
- **`test_layer0_constraint.py`** - Test suite verifying toggle functionality
- **`POSTGRES_COMPLETE.md`** - Database ready for training
- **`ARITHMETIC_PRIMITIVE.md`** - Biomimetic arithmetic primitive specification

## Next Steps

1. ✅ PostgreSQL database populated (10,000 iterations)
2. ✅ Layer 0 constraint configurable
3. ⏭️ Create training script with PostgreSQL loader
4. ⏭️ Launch pre-training with constraint enabled
5. ⏭️ Monitor for grokking on foundational skills

---

**Status**: ✅ Complete and ready for training
**Blockers**: None
**Next Task**: Create training script with PostgreSQL loader
