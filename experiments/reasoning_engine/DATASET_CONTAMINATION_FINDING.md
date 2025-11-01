# Dataset Contamination Finding: ARC Visual Reasoning

**Date:** November 1, 2025
**Status:** Critical - impacts primitive count measurements
**Impact:** Layer 0 primitive count inflated by visual/spatial primitives

---

## Problem Identified

The current training dataset includes **ARC (Abstraction and Reasoning Corpus)**, which contains **visual grid-based puzzles**, not semantic text primitives.

### ARC Dataset Format

```
0550
  000000000000000
  0000000000
  5555545545
  19458383766692347961333
Example 1:
  011
  111100000000
  00000000020
```

These are **spatial/visual reasoning patterns**, encoding primitives like:
- Grid positions
- Pattern repetition
- Spatial transformations
- Visual symmetry

### Impact on Primitive Analysis

**Current Layer 0 measurement:**
- **60 primitives** (from `analyze_primitives.py`)
- **But:** Includes visual/spatial primitives from ARC dataset
- **True semantic text primitives:** Likely < 60

**Contamination mechanism:**
- ARC forces the model to learn grid coordinates, pattern recognition
- These are fundamentally different primitives than text semantics
- Layer 0 should measure **pure semantic text primitives** only

---

## Current Dataset Composition

From `balanced_dataloader.py`:

```python
BALANCED_DOMAINS = [
    'MATH',            # ✓ Text-based mathematics
    'gsm8k_balanced',  # ✓ Text-based word problems
    'arc',             # ✗ VISUAL grid reasoning ← PROBLEM
    'logic_reasoning', # ✓ Text-based logic
    'lsat',            # ✓ Text-based analytical
    'folio',           # ✓ Text-based first-order logic
    'mbpp',            # ✓ Text-based code
    'gutenberg'        # ✓ Text-based literature
]
```

**Dataset sizes:**
```
MATH             416K (text math)
gsm8k_balanced   299K (text word problems)
arc              149K (VISUAL GRIDS) ← Remove
logic_reasoning   51K (text logic)
lsat             7.7K (text analytical)
folio            118K (text logic)
mbpp              96K (text code)
gutenberg        581K (text literature)
```

---

## Proposed Fix: Text-Only Dataset

### Remove:
- **ARC** (149K) - Visual grid reasoning

### Add (Text-Only Replacements):

**Option 1: Expand existing text domains**
```python
BALANCED_DOMAINS_TEXT_ONLY = [
    'MATH',            # Keep - 416K
    'gsm8k',           # Use FULL gsm8k (889K vs 299K balanced)
    'logic_reasoning', # Keep - 51K
    'lsat',            # Keep - 7.7K
    'folio',           # Keep - 118K
    'mbpp',            # Keep - 96K
    'gutenberg',       # Keep - 581K
    'ethics',          # Add - 2.5M (moral reasoning)
]
```

**Option 2: Add pure text reasoning datasets**
```python
BALANCED_DOMAINS_TEXT_ONLY = [
    'MATH',            # Mathematics - 416K
    'gsm8k',           # Word problems - 889K
    'logic_reasoning', # Syllogisms - 51K
    'lsat',            # Analytical - 7.7K
    'folio',           # First-order logic - 118K
    'prontoqa',        # Logic proofs - 9.3K
    'mbpp',            # Code - 96K
    'gutenberg',       # Literature - 581K
    'humaneval',       # Code reasoning - 42K
]
```

**Recommended: Balanced Text-Only (8 domains)**
```python
BALANCED_DOMAINS_TEXT_ONLY = [
    'MATH',            # Competition math - 416K
    'gsm8k',           # Full word problems - 889K (instead of balanced 299K)
    'logic_reasoning', # Syllogisms - 51K
    'folio',           # First-order logic - 118K
    'prontoqa',        # Logic proofs - 9.3K
    'mbpp',            # Code algorithms - 96K
    'gutenberg',       # Literature/narrative - 581K
    'ethics',          # Moral reasoning - 2.5M
]

Total: ~4.6MB (vs current ~1.7MB)
```

---

## Expected Impact on Primitive Counts

### Current (with ARC contamination):
```
Layer 0:  60 primitives (inflated by visual patterns)
Layer 1: 129 primitives
Layer 2: 158 primitives
Layer 3: 171 primitives
Layer 4: 176 primitives
Layer 5: 175 primitives
```

### Expected (text-only):
```
Layer 0:  ~40-50 primitives (pure semantic text)
Layer 1: ~110-120 primitives
Layer 2: ~145-155 primitives
Layer 3: ~165-175 primitives
Layer 4: ~175-185 primitives
Layer 5: ~175-185 primitives
```

**Hypothesis:** True semantic primitives at Layer 0 are **40-50**, not 60.

**Implication:** Even MORE overcapacity than we thought:
- Provided: 256 neurons
- Used (text-only): ~45 primitives
- **Unused capacity: ~82%** (vs current 77%)

---

## Re-Analysis Required

After retraining on text-only dataset:

1. **Re-run primitive analysis** (`analyze_primitives.py`)
   - Measure true semantic Layer 0 count
   - Expected: 40-50 primitives

2. **Re-run activation density** (`analyze_connection_density.py`)
   - Verify density patterns hold for text-only
   - Expected: Same 1.7× effective rank growth

3. **Compare primitive composition**
   - Current model: mixed text + visual
   - New model: pure text semantics
   - Analyze what changed

---

## Implementation Plan

### Immediate (Next Training Run):

1. **Update `balanced_dataloader.py`:**
```python
BALANCED_DOMAINS_TEXT_ONLY = [
    'MATH',
    'gsm8k',           # Use full, not balanced
    'logic_reasoning',
    'folio',
    'prontoqa',        # Add
    'mbpp',
    'gutenberg',
    'ethics',          # Add
]
```

2. **Train 6×256 model (text-only baseline)**
   - Same architecture as current
   - Clean measurement baseline
   - Expected: 40-50 Layer 0 primitives

3. **Re-run all analyses:**
   - Primitive counts
   - Activation density
   - Effective rank

### Future (12×256 Experiment):

After establishing clean text-only baseline:
- Scale to 12×256 on **pure text domains**
- Measure primitive evolution (40 → ?)
- Test compositional depth hypothesis

---

## References

- Current model: `balanced_20251101_084732`
- Primitive analysis: `runs/balanced_20251101_084732/primitive_analysis.json`
- Density analysis: `runs/balanced_20251101_084732/activation_density_analysis.json`
- ARC dataset: `data/processed/arc/train.txt` (149K visual grids)

---

**Action Required:** Replace ARC with text-only domains before next training run.

**Priority:** High - affects all primitive measurements and theoretical conclusions.
