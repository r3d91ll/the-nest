# ARCHIVED: BDH_Progressive_256-Full

**Date Archived**: 2025-11-08  
**Status**: Superseded - Never Launched

## Reason for Archival

This experiment was designed to compare **unconstrained Layer 0** (256 neurons) vs **constrained Layer 0** (85 neurons) in the progressive training framework.

However, results from **BDH_Paper_85-Control** (unconstrained) vs **BDH_Paper_85-L0** (constrained) demonstrated that:

1. Unconstrained Layer 0 plateaus faster (loss ~0.35-0.40)
2. Constrained Layer 0 achieves superior performance (occasional 99%+ accuracy)
3. More neurons does NOT improve learning

**Conclusion**: Layer 0 constraint is beneficial. No need to test unconstrained variant in progressive framework.

## Replacement Experiment

**BDH_Progressive_256-Full** is superseded by:
- **BDH_Paper_85-L0_ManualInit** - Manual Layer 0 initialization with linguistic features

This new experiment tests whether manually initialized Layer 0 (with structured linguistic features) outperforms random initialization.

## Original Hypothesis (Preserved)

Progressive layer-by-layer training WITHOUT L0 constraint (full 256 vocabulary) - control comparison to determine if top-k constraint is necessary.

**Result**: Top-k constraint IS necessary. This experiment deemed unnecessary.

---

**Files Preserved**: README.md, code/train_progressive.py (for reference)  
**Data**: Shared with BDH_Progressive_85-L0 (no deletion needed)
