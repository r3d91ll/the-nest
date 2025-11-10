# BDH_GSM8k_batch_test

**Experiment Type**: Batch Size Test - Math Reasoning Dataset
**Created**: 2025-11-09
**GPU Assignment**: GPU2 (RTX 2000 Ada - 16GB)
**Status**: Testing batch_size impact on smaller GPU with focused dataset

## Hypothesis

Same as v3, but on **math-specific data** with **memory-constrained GPU**:
- batch_size=8 (8x improvement over batch_size=1)
- GSM8k: Grade school math word problems
- GPU2: 16GB forces efficiency, enables rapid iteration

## Why GSM8k + GPU2?

**Dataset rationale:**
- GSM8k = Pure math reasoning (vs v3's mixed philosophy data)
- Smaller dataset = Faster epochs = Quicker feedback
- Math problems have clear right/wrong = Clean accuracy signal

**GPU2 rationale:**
- 16GB constraint = Find minimum viable batch_size
- Faster experiments = Rapid hypothesis testing
- Parallel with v3 on GPU1 = Compare datasets simultaneously

## Configuration

| Parameter | Value | Reason |
|-----------|-------|--------|
| Architecture | 6×256D×4heads | Default BDH |
| batch_size | 8 | Max safe for 16GB GPU2 |
| Dataset | GSM8k | Math word problems |
| Learning Rate | 1e-4 | Same as v3 |
| Max Iterations | 100,000 | Same stopping conditions |

## Expected Outcomes

**If batch_size=8 reduces volatility:**
- ✅ Confirms batch_size effect is real
- ✅ Works even on memory-constrained GPU
- ✅ GPU2 viable for rapid prototyping

**If volatility persists:**
- Dataset-dependent issue (math vs philosophy)
- Need even larger batch_size
- Or different problem entirely

## GPU2 as Rapid Iteration Platform

This validates GPU2 for:
- Quick dataset experiments
- Hyperparameter sweeps
- Architecture variants
- Before committing A6000 time
