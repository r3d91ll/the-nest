# Pedagogical Curriculum - Replication Study

**Experiment Type**: Replication / Verification
**Created**: 2025-11-05
**Purpose**: Verify rapid grokking result is reproducible, not a statistical fluke

---

## Hypothesis

**NULL HYPOTHESIS**: The rapid grokking observed in `pedagogical_curriculum_control`
(run_20251105_164721) was a statistical fluke or random initialization effect.

**ALTERNATIVE HYPOTHESIS**: The rapid grokking is reproducible and results from the
combination of Hebbian learning + proper pedagogical curriculum.

---

## Original Result to Replicate

**Run**: `pedagogical_curriculum_control/runs/run_20251105_164721`

**Key Findings**:
- **Grokking at iteration 670**: First negative generalization gap
- **Final state (iteration 1,160)**:
  - Train loss: 0.000121
  - Val loss: 0.000068
  - Gap: -0.000053 (negative!)
- **Duration**: ~13 minutes
- **Gap maintained**: 490+ consecutive iterations with val_loss < train_loss

---

## Replication Protocol

### Exact Configuration Match

**Model Architecture**:
- Layers: 12
- Embedding dimension: 1024
- Attention heads: 16
- Parameters: ~403M
- Layer 0 constraint: ❌ DISABLED (control)
- Dropout: 0.1
- MLP multiplier: 128

**Training Hyperparameters**:
- Learning rate: 0.0001 (fixed)
- Batch size: 1
- Block size: 1024
- Max iterations: 100,000
- Optimizer: AdamW
- Validation interval: 10 iterations

**Pedagogy**: Complete Curriculum (Identical)
- Foundation (every iteration):
  - Level 0: 256 ASCII primitives
  - Level 1: 18,252 English syllables
  - Level 2: 2,560 words with syllabification
- Application (cycling):
  - Level 3: 12 high school texts
  - Level 4: 12 undergraduate texts
  - Level 5: 24 advanced texts

**Dataset**: Same files from `training-datasets/pedagogies/`

**Code**: Exact copy of `pedagogical_curriculum_control/code/train.py`

### What We're Testing

**Replication Success Criteria**:
1. ✅ Grokking occurs within 1,500 iterations (allowing 2x margin)
2. ✅ Negative generalization gap achieved
3. ✅ Gap remains negative for 100+ consecutive iterations
4. ✅ Final losses in similar range (< 0.001)

**Strong Replication** (would be remarkable):
- Grokking at 600-800 iterations (within 20% of original)
- Final gap: -0.00003 to -0.00007 (similar magnitude)
- Similar loss trajectory shape

**Weak Replication** (still validates hypothesis):
- Grokking at 800-1,500 iterations (faster than typical 10K+)
- Any negative gap maintained for 100+ iterations
- Significantly faster than transformer baselines

**Failure to Replicate**:
- No negative gap by 2,000 iterations
- Loss plateaus without grokking
- Overfitting (positive gap that grows)

---

## Experimental Controls

### What We're Keeping Constant
- ✅ Model architecture (exact match)
- ✅ Hyperparameters (exact match)
- ✅ Training code (exact copy)
- ✅ Dataset (same files)
- ✅ Pedagogy (same curriculum structure)
- ✅ Device (GPU, same hardware)

### What Will Vary (Natural Sources of Variance)
- Random weight initialization (PyTorch default seed)
- Data shuffling within levels (if any)
- GPU scheduling and memory allocation
- System background processes

### Additional Verification (Optional)
If this replication succeeds, we can run:
- **Replication #3**: Different random seed (manual)
- **Replication #4**: Different GPU (test hardware independence)
- **Ablation #1**: Remove syllables (test necessity of L1)
- **Ablation #2**: Remove foundation prepending (test repetition importance)

---

## Success Metrics

### Primary Metric: Time to Grokking
- **Original**: 670 iterations
- **Expected range**: 400-1,200 iterations (allowing 2x variance)
- **Baseline comparison**: Typical grokking = 10,000-100,000 iterations

### Secondary Metrics
1. **Final generalization gap**: Should be negative
2. **Gap stability**: Should maintain for 100+ iterations
3. **Loss magnitude**: Both losses < 0.001
4. **Training time**: Should complete in < 30 minutes

### Statistical Analysis
If replication succeeds:
- Calculate mean and std dev across runs (original + replications)
- Determine if variance is acceptable
- Establish confidence interval for "time to grokking"
- Compare to transformer baseline (if available)

---

## Implications

### If Replication Succeeds
**Confirms**:
- Hebbian learning + pedagogy enables rapid grokking
- Result is reproducible and not a fluke
- Architectural hypothesis is validated
- Curriculum design is effective

**Next Steps**:
- Run ablation studies (remove components)
- Test on different datasets/tasks
- Compare to transformer baseline
- Publish findings with replication data

### If Replication Fails
**Possible Causes**:
- Original result was statistical fluke (lucky initialization)
- Hidden dependency on random seed
- Environmental factor (GPU state, memory)
- Bug or issue with original run

**Next Steps**:
- Run multiple replications with different seeds
- Check for code bugs or configuration drift
- Investigate environmental factors
- Re-evaluate hypothesis

### If Replication Shows High Variance
**Interpretation**:
- Effect is real but sensitive to initialization
- Some initializations converge faster than others
- May need ensemble or multiple runs

**Next Steps**:
- Run 5-10 replications to characterize distribution
- Identify initialization strategies that work best
- Study what makes some initializations better

---

## Launch Command

```bash
cd /home/todd/olympus/models/BDH/experiments/pedagogical_curriculum_replication
source ../../venv/bin/activate
CUDA_VISIBLE_DEVICES=0 nohup python3 -u code/train.py --clean-start > training.log 2>&1 &
```

Monitor:
```bash
tail -f training.log
```

Check progress:
```bash
# Look for negative gap
tail -50 runs/*/metrics.jsonl | grep -E '"val_loss".*"train_loss"'
```

---

## Expected Timeline

- **Iterations 0-300**: Rapid initial convergence
- **Iterations 300-700**: Look for negative gap emergence
- **Iterations 700-1,500**: Confirm gap stability (if detected)
- **Decision point**: After 2,000 iterations

If no grokking by 2,000 iterations, either:
1. Let run to 5,000 (allow more time)
2. Stop and analyze failure
3. Run additional replications

---

## Documentation

All results will be documented:
- `runs/run_YYYYMMDD_HHMMSS/metrics.jsonl` - Full training history
- `runs/run_YYYYMMDD_HHMMSS/config.json` - Exact configuration
- `REPLICATION_RESULTS.md` - Analysis of replication outcome
- Comparison plots: original vs. replication

---

## Critical Questions

1. **Does grokking occur within 1,500 iterations?**
2. **Is the generalization gap negative?**
3. **How does the timing compare to the original (670 iters)?**
4. **Is the variance acceptable for claiming reproducibility?**

**This is crucial**: A single remarkable result means little. Replication
establishes whether this is a real phenomenon or a lucky accident.

---

**Status**: READY TO LAUNCH
**Next**: Launch replication and compare results
