# BDH_Philosophy_Conversational_POC_v3

**Experiment Type**: Batch Size Test with Proper Architecture
**Created**: 2025-11-09
**GPU Assignment**: GPU1 only
**Status**: Using DEFAULT BDH architecture (6×256D×4heads ~25M params)

## Critical Discovery: Cognitive Thrashing

**Previous POC experiments used WRONG architecture:**
- ❌ Used: 12 layers × 1024D × 8 heads (~403M params)
- ✅ Paper default: 6 layers × 256D × 4 heads (~25M params)
- **16x larger encoder matrix**, **2x larger N dimension**

**"Cognitive Thrashing" Observed During Inference:**
- Memory stepped UP as each iteration allocated tensors
- Dropped DOWN when PyTorch freed previous iteration
- Cycled 12 times through iterations
- Settled at 50-80% VRAM = **degraded capacity**
- **Could not complete coherent thought** - OOM pressure truncated reasoning

**Root cause**: `xy_sparse = x_sparse * y_sparse` (Hebbian product)
- Creates (batch, n_head, seq_len, N) tensor **at each iteration**
- With N=16,384 and 12 iterations: **Massive memory pressure**
- Model thrashed between allocations, never stable

## Why v3 Exists - Two-Part Problem

**Part 1: Volatility Problem**
- Run 1/2/v2: batch_size=1 showed massive loss volatility
- Hypothesis: Gradient variance from single samples

**Part 2: Architecture Problem**
- POC experiments used 16x larger model than paper default
- Could NOT test batch_size > 4 due to OOM
- Even batch_size=4 caused cognitive thrashing

**v3 Solution**: Use DEFAULT architecture + larger batch_size

## v3 Hypothesis & BDH-Specific Convergence

**batch_size=1 → extreme gradient variance** (single sample updates)
**batch_size=32 → smooth gradients** (average across 32 samples)

### What is "Convergence" for BDH?

**NOT Transformer-style convergence** (loss plateau only):
- ❌ Loss volatility <0.2 alone is INSUFFICIENT
- ❌ Can plateau from limited data exposure (only 3.68 epochs in Run 1)
- ❌ Doesn't indicate Hebbian learning occurred

**PROPER BDH Convergence requires:**
1. ✅ **Loss stability**: Volatility <0.15 over 2K iterations
2. ✅ **Hebbian saturation**: Encoder/decoder norm growth <1% over 2K iterations
3. ✅ **Minimum iterations**: At least 10K iterations (ensure Hebbian learning time)
4. ✅ **Synaptic strengthening**: Encoder/decoder norms growing then plateauing

### Why This Matters

**Run 1 Result (6K iterations):**
- Loss converged (volatility 0.19)
- BUT: No Hebbian metrics tracked
- BUT: Only 3.68 epochs through data
- **Question**: Did Hebbian learning occur or just backprop memorization?

**Run 2 Will Track:**
- `encoder_norm`: Hebbian encoder synaptic strength
- `decoder_norm`: Hebbian decoder synaptic strength
- `encoder_v_norm`: Value encoder strength
- Growth rate over time → saturation indicates true convergence  
**batch_size=512 → smooth gradients** (average across 512 samples)

**Prediction**: Volatility will drop from Δ1.0+ to Δ<0.3 with batch_size=512.

## Configuration

| Parameter | Previous Experiments | v3 (This Test) |
|-----------|---------------------|----------------|
| batch_size | 1 | **512** |
| GPUs | Single GPU | **GPU0 + GPU1 (DataParallel)** |
| Learning Rate | Various | **1e-4** (same as Run 1) |
| Max Iterations | 58,593 | **~1,147** (same total data) |
| Total Data | 58,593 samples | 58,624 samples (1,147 × 512) |

**Key**: ONLY batch_size changed - isolates it as the single variable.

## Architecture

- 12 iterations × 1024D × 8 heads (~403M params)
- Hebbian learning enabled
- Character-level (vocab_size=256, block_size=256)

## Dataset

Same as all POC experiments:
- Philosophy conversational data (classical + modern)
- ~15 MB total
- Symlinked from `../BDH_Philosophy_Conversational_POC/data/`

## Success Criteria

**✅ SUCCESS**: Final 100 iterations loss range <0.3 (vs 1.0+ previously)  
**⚠️ PARTIAL**: Volatility reduced to 0.3-0.5 (better but not stable)  
**❌ FAILURE**: Volatility >0.8 (batch size not the issue)

## Hardware

**GPUs**: 2× RTX A6000 (48 GB each) with NVLink (56 GB/s)  
**Memory**: ~39 GB per GPU (9 GB headroom)  
**Duration**: ~1-2 hours (1,147 iterations × 3-5 sec/iter)

## Expected Outcomes

**If volatility eliminated**:
- Proves batch_size was the critical factor
- batch_size=512 becomes new standard
- All previous experiments can be reinterpreted

**If volatility persists**:
- Rules out batch size as root cause
- Suggests Hebbian learning or architecture issue
- Need different approach

