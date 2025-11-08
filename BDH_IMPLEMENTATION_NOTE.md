# BDH Implementation Note

**Date**: 2025-11-06
**Change**: Switched to canonical Pathway BDH implementation

---

## Summary

We replaced our custom `bdh.py` with the canonical implementation from [Pathway's BDH repository](https://github.com/pathwaycom/bdh).

## Files

- **`bdh.py`**: Now contains canonical Pathway implementation (pure paper architecture)
- **`bdh_custom.py`**: Backup of our previous version with Layer 0 constraints

## Key Differences

### Canonical BDH (`bdh.py`)
✅ Pure implementation from the paper
✅ No custom constraints
✅ Used for BDH_Paper_500M experiment

**BDHConfig:**
```python
n_layer: int = 6
n_embd: int = 256
dropout: float = 0.1
n_head: int = 4
mlp_internal_dim_multiplier: int = 128
vocab_size: int = 256
```

### Custom BDH (`bdh_custom.py`)
❌ Experimental modifications
❌ Not used for canonical experiments
✅ Available if we need Layer 0 constraints

**Additional config parameters:**
```python
layer0_constraint_enabled: bool = True
layer0_strategy: str = "spiral"  # or "random"
```

**Additional features:**
- `generate_spiral_positions()` function
- Layer 0 top-k masking in forward pass
- Spiral or random neuron selection strategies

## Experimental Strategy

### **Experiment 1: BDH_Paper_500M (Canonical)**
**Goal**: Test if pedagogical training naturally drives primitives to Layer 0

**Architecture**: Canonical BDH (no constraints)
- 12 layers × 1140D × 10 heads
- 499.6M parameters
- No Layer 0 masking

**Measurement**: Track layer-wise activation to see where ~256 active neurons concentrate

**Outcomes**:
- ✅ **If primitives settle on Layer 0**: Pedagogy works without constraints!
- ❌ **If primitives scatter**: Need architectural constraint (use `bdh_custom.py`)

### **Experiment 2: BDH_Paper_500M_Constrained (If Needed)**
**Goal**: Force primitives to Layer 0 if natural settlement fails

**Architecture**: Custom BDH with `layer0_constraint_enabled=True`
- Same 12 layers × 1140D × 10 heads configuration
- Layer 0 top-k(256) constraint enforced
- Use `bdh_custom.py` instead of canonical

**Comparison**: Does constraint improve or hurt performance?

## Why This Approach?

**Scientific Rigor**: We want to test if the BDH architecture + pedagogical training is sufficient for primitive formation, without assuming we need custom constraints.

**Hypothesis Testing**:
1. **Null hypothesis**: Canonical BDH with pedagogy doesn't concentrate primitives at Layer 0
2. **Alternative hypothesis**: Pedagogy + backprop naturally drives primitive settlement

**Falsification**: If Experiment 1 shows primitives scatter, we reject the hypothesis and move to Experiment 2 with constraints.

## How to Switch Between Implementations

### Use Canonical (Default):
```python
from bdh import BDH, BDHConfig  # Imports canonical version

config = BDHConfig(
    n_layer=12,
    n_embd=1140,
    n_head=10,
    # No layer0 parameters
)
```

### Use Custom (If Needed):
```python
import bdh_custom as bdh  # Import custom version

config = bdh.BDHConfig(
    n_layer=12,
    n_embd=1140,
    n_head=10,
    layer0_constraint_enabled=True,
    layer0_strategy="spiral"  # or "random"
)
model = bdh.BDH(config)
```

## Verification

Both implementations tested with 12-layer, 1140D, 10-head config:
- ✅ Canonical: 499,630,080 parameters (499.6M)
- ✅ Custom: Same parameter count when constraints disabled

---

**Decision Point**: After BDH_Paper_500M completes, we'll analyze layer activations and decide whether Experiment 2 is needed.
