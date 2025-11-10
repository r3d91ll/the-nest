# BDH Philosophy Conversational POC v2 (with LR Decay)

**Created**: 2025-11-09
**Status**: ⚠️ **SUPERSEDED BY v3** - Used incorrect architecture (12×1024D instead of default 6×256D)
**Version**: 2.0

---

## ⚠️ SUPERSEDED NOTICE

**This experiment used WRONG architecture:**
- Used: 12 layers × 1024D × 8 heads (~403M params)
- Should have used: 6 layers × 256D × 4 heads (~25M params - default BDH)
- Created N=16,384 internal dimension (vs default N=8,192)
- Caused cognitive thrashing during inference
- Made batch_size > 1 impossible due to OOM

**Superseded by**: `BDH_Philosophy_Conversational_POC_v3/`
- Uses correct default architecture (6×256D×4heads)
- batch_size=32 (proper gradient averaging)
- Hebbian metrics tracked
- BDH-specific convergence criteria

**v2's LR decay hypothesis may be revisited in future with correct architecture.**

---

## Changes from v1

**v1 Issue**: Training instability starting at iteration ~33K (loss spiking from 0.76 → 1.70, accuracy dropping from 77% → 54%)

**v2 Solution**: Added **cosine learning rate decay** starting at iteration 30,000:
- Iterations 0-30K: Constant LR = 1e-4 (same as v1)
- Iterations 30K-58.6K: Cosine decay from 1e-4 → 1e-5 (10x reduction)
- Goal: Prevent late-training instability while maintaining early learning rate

## Hypothesis

Natural conversational philosophy data drives iteration-depth specialization through Hebbian self-organization, **without** pedagogical staging or architectural constraints.

**Key Question**: Does the model learn task-appropriate iteration depths from data complexity alone?

## Research Questions

1. **Does LR decay prevent the instability seen in v1?**
   - Compare loss/accuracy curves after iteration 30K
   - Expected: Smooth convergence vs. v1's volatility

2. **Does iteration-depth specialization still emerge?**
   - Hypothesis: LR decay shouldn't prevent specialization (architectural property)
   - Compare iteration-depth activation patterns to v1

3. **What is the final performance ceiling?**
   - v1 reached ~77% accuracy before instability
   - v2 should reach similar or better with stable convergence

## Experimental Design

### Dataset (Same as v1)

**15M characters** interleaved from:
- **25% Classical Philosophy**: Plato, Aristotle, Descartes, Kant (epistemic foundations)
- **50% CS Stack Exchange**: Programming discussions (technical reasoning)
- **25% Reddit Philosophy**: Modern conversational philosophy

**Encoding**: Byte-level (vocab_size=256, 1 char = 1 token)

### Architecture (Same as v1)

- **12 iterations** through shared encoder/decoder
- **1024D** embedding dimension
- **8 attention heads**
- **~403M parameters**
- **NO Layer 0 constraint** (control condition)

### Training Configuration

| Parameter | Value | Notes |
|-----------|-------|-------|
| Batch Size | 1 | Single sequence |
| Block Size | 256 | Training context |
| Max Iterations | 58,593 | Full pass through 15M chars |
| Initial LR | 1e-4 | Same as v1 |
| LR Decay Start | 30,000 | **NEW: Before instability** |
| LR Decay End | 58,593 | End of training |
| Min LR | 1e-5 | 10x reduction |
| Decay Schedule | Cosine | Smooth transition |
| Device | **cuda:1** | **GPU1 (v1 on GPU0)** |
| Expected Time | ~5 hours | Same as v1 |

### LR Decay Schedule

```python
def get_lr(iteration):
    if iteration < 30000:
        return 1e-4  # Constant phase

    if iteration >= 58593:
        return 1e-5  # Floor

    # Cosine decay: 1e-4 → 1e-5
    decay_ratio = (iteration - 30000) / (58593 - 30000)
    coeff = 0.5 * (1.0 + cos(π * decay_ratio))
    return 1e-5 + (1e-4 - 1e-5) * coeff
```

**Visual**:
```
LR
1e-4 |●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●╮
     |                              ╲
     |                               ╲
     |                                ╲
1e-5 |                                 ●●●●●
     └─────────────────────────────────────
     0        30K                    58.6K
              ↑ Decay starts here
```

## Success Metrics

### Primary: Stability Comparison

**Iterations 30K-40K** (critical window where v1 failed):
- ✅ Loss: Monotonic decrease (no spiking)
- ✅ Accuracy: Steady increase or plateau (no drops)
- ✅ Perplexity: Smooth curve

### Secondary: Final Performance

- **Loss**: < 0.5 (target)
- **Accuracy**: > 80% (stretch goal)
- **Convergence**: Within 5% of best by iteration 50K

### Tertiary: Iteration-Depth Specialization

- **Early iterations** (0-3): High activation (primitive processing)
- **Middle iterations** (4-7): Moderate activation (composition)
- **Deep iterations** (8-11): Context-dependent (complex reasoning)

## Comparison to v1

| Metric | v1 (No Decay) | v2 (Cosine Decay) |
|--------|---------------|-------------------|
| GPU | cuda:0 | **cuda:1** |
| LR Schedule | Constant 1e-4 | 1e-4 → 1e-5 @ 30K |
| Stability @ 35K | ❌ Loss spiking | ✅ TBD |
| Final Accuracy | ~77% (unstable) | ✅ TBD |
| Training Time | ~8 hours | ~5 hours (expected) |

## Expected Outcomes

### Best Case
- Smooth convergence throughout training
- Final accuracy > 80%
- Clear iteration-depth specialization emerges
- **Conclusion**: LR decay solves instability without hurting emergence

### Moderate Case
- Improved stability vs. v1 (no catastrophic spikes)
- Final accuracy ~75-80%
- Iteration-depth patterns similar to v1
- **Conclusion**: LR decay helps, but ceiling may be data/architecture limited

### Worst Case
- LR decay starts too early, slows learning
- Final accuracy < v1's peak (77%)
- Iteration-depth specialization weaker
- **Conclusion**: Need to adjust decay schedule (later start or gentler slope)

## Analysis Plan

1. **Real-time monitoring**: Dashboard on port 8081 during training
2. **Post-training comparison**:
   - Overlay v1 vs v2 loss/accuracy curves
   - Compare iteration-depth activations at same checkpoints
   - Qualitative generation samples
3. **Documentation**: Update this README with actual results

## Hardware Configuration

- **Device**: cuda:1 (GPU1)
- **Port**: 8081 (dashboard v2)
- **Screen Session**: `train_phil_poc_v2`
- **Log**: `experiments/BDH_Philosophy_Conversational_POC_v2/training.log`

## Launch Instructions

```bash
cd /home/todd/olympus/models/BDH
source venv/bin/activate

# Launch training in screen session
cd experiments/BDH_Philosophy_Conversational_POC_v2/code
screen -dmS train_phil_poc_v2 bash -c "source ../../../venv/bin/activate && python3 -u train.py --clean-start > ../training.log 2>&1"

# Monitor progress
screen -r train_phil_poc_v2          # Attach to session
tail -f ../training.log              # Watch logs

# View dashboard
python3 -m src.utils.dashboard_v2.app --port 8081
# http://localhost:8081
```

## Files

- `code/train.py` - Training script with LR decay
- `data/interleaved_15M.txt` - Symlink to v1 dataset
- `runs/{timestamp}/` - Output directory
  - `config.json` - Full configuration
  - `metrics.jsonl` - Per-iteration metrics
  - `checkpoints/` - Model checkpoints (every 5K iterations)

## Notes

- Dataset is **shared with v1** (symlink)
- Both experiments can run **concurrently** (v1 on GPU0, v2 on GPU1)
- Dashboard v2 auto-discovers both experiments
- LR decay is **only architectural change** (controlled experiment)
