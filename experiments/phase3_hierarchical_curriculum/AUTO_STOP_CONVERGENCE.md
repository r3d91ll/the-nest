# Auto-Stop at 90% Convergence

**Feature**: Both experiments automatically stop when they reach 90% convergence
**Created**: 2025-11-04

---

## How It Works

### Convergence Calculation

```
Convergence % = ((Initial Loss - Current Loss) / Initial Loss) × 100
```

**Example**:
- Initial loss (iteration 10): 2.0
- Current loss (iteration 5000): 0.2
- Convergence: ((2.0 - 0.2) / 2.0) × 100 = **90%**

### Tracking Method

1. **Baseline Loss** (iteration 10):
   - Set after 10 iterations for stability
   - Logged: `"Baseline loss set: X.XXXX"`

2. **Moving Average** (100-iteration window):
   - Tracks recent losses to smooth out noise
   - Prevents false positives from single low-loss iterations

3. **Convergence Check** (starts at iteration 1000):
   - Checked every iteration after 1000
   - Stops when: `convergence >= 90.0%`

### Auto-Stop Behavior

When 90% convergence is reached:

```
================================================================================
✓ 90% CONVERGENCE REACHED at iteration 5432
  Initial loss: 2.0134
  Current loss: 0.2013
  Convergence: 90.0%
================================================================================

Final checkpoint: checkpoint_iter_5432.pt
```

**Actions**:
1. Saves final checkpoint
2. Logs convergence achievement to `metrics.jsonl`
3. Breaks training loop
4. Closes dataset
5. Prints summary

---

## Output During Training

### Progress Display

```
Iter     Epoch  Loss       LR         Conv%    Time
--------------------------------------------------------------------------------
100      1      1.7362     0.000300   ---      34.5s
200      1      0.6310     0.000300   ---      69.1s

  Baseline loss set: 1.7362

300      1      0.4821     0.000300   12.3%    103.7s
400      1      0.3215     0.000300   32.1%    138.2s
...
5000     40     0.2013     0.000300   88.4%    1750.0s
5100     40     0.1987     0.000300   89.2%    1785.0s
5200     41     0.1945     0.000300   90.1%    1820.0s

================================================================================
✓ 90% CONVERGENCE REACHED at iteration 5234
  Initial loss: 1.7362
  Current loss: 0.1734
  Convergence: 90.0%
================================================================================
```

### Metrics Logged

**Every iteration** (`metrics.jsonl`):
```json
{
  "iteration": 5234,
  "timestamp": 1699123456.789,
  "loss": 0.1734,
  "lr": 0.0003,
  "elapsed_time": 1823.4,
  "epoch": 41,
  "convergence_pct": 90.0
}
```

**At convergence** (final entry):
```json
{
  "iteration": 5234,
  "timestamp": 1699123456.789,
  "loss": 0.1734,
  "lr": 0.0003,
  "elapsed_time": 1823.4,
  "epoch": 41,
  "convergence_pct": 90.0,
  "converged": true
}
```

---

## Comparison: Spiral vs Random

Both experiments have **identical convergence criteria**, enabling fair comparison:

| Metric | Spiral | Random |
|--------|--------|--------|
| Baseline loss | Set at iteration 10 | Set at iteration 10 |
| Convergence threshold | 90% | 90% |
| Moving average window | 100 iterations | 100 iterations |
| Check start | Iteration 1000 | Iteration 1000 |

**Key Questions**:
- Which reaches 90% convergence first?
- Which has smoother convergence trajectory?
- Which achieves lower final loss?

---

## Configuration

### Parameters (in train.py)

```python
# Convergence tracking
initial_loss = None              # Set at iteration 10
convergence_window = []          # Last 100 losses
convergence_threshold = 0.90     # 90% convergence
convergence_check_start = 1000   # Start checking after 1000 iters
converged_early = False          # Flag for early stop
```

### Customization

To change convergence threshold, edit `train.py`:

```python
convergence_threshold = 0.95  # 95% convergence (more strict)
# or
convergence_threshold = 0.85  # 85% convergence (less strict)
```

To change when checking starts:

```python
convergence_check_start = 500   # Start earlier
# or
convergence_check_start = 2000  # Start later
```

---

## Expected Behavior

### Scenario 1: Converges Before Max Iterations

```bash
Training runs for 5,234 iterations (instead of 100,000)
Final: "✓ Training complete (converged at 90%)"
Time saved: ~95% of compute time
```

### Scenario 2: Reaches Max Iterations

```bash
Training runs for full 100,000 iterations
Final: "✓ Training complete (max iterations reached)"
Convergence: 78.3% (didn't reach 90%)
```

### Scenario 3: Fast Convergence

```bash
Training converges at iteration 2,000
Saves ~98% of compute time
Both experiments may finish in under 1 hour
```

---

## Checkpoint Behavior

### Normal Checkpoints (every 5,000 iterations)

```
checkpoints/
├── checkpoint_iter_5000.pt
├── checkpoint_iter_10000.pt
└── checkpoint_latest.pt
```

### Early Stop Checkpoint

```
checkpoints/
├── checkpoint_iter_5000.pt
├── checkpoint_iter_5234.pt  ← Final (converged)
└── checkpoint_latest.pt     ← Same as iter_5234
```

**No duplicate saves**: Final checkpoint only saved once

---

## Dashboard Integration

The unified dashboard (http://localhost:8080) will show:

**Metrics Tab**:
- Convergence percentage curve
- "Converged: True" indicator
- Actual iterations vs. max iterations

**Comparison**:
- Side-by-side convergence curves
- Which experiment converged first
- Final convergence percentages

---

## Troubleshooting

### Problem: Converges too early (< 1000 iterations)

**Cause**: Learning rate too high, loss dropping too fast
**Solution**: This is good! Model is learning efficiently

### Problem: Never converges (stuck at 85%)

**Cause**: Model capacity, data difficulty, or LR too low
**Solution**:
- Check loss is still decreasing
- May need more iterations
- Consider adjusting LR

### Problem: Convergence percentage > 100%

**Cause**: Loss went below zero or calculation error
**Solution**: Clamped to 100% in code (should not happen)

### Problem: False convergence (converges then diverges)

**Cause**: 100-iteration window might not be enough
**Solution**: Increase window size:
```python
if len(convergence_window) > 200:  # Larger window
    convergence_window.pop(0)
```

---

## Benefits

### Compute Savings

If model converges at 10k iterations instead of 100k:
- **Time saved**: 90% (~8 hours on GPU)
- **Energy saved**: 90% (~250W × 8 hours = 2 kWh)
- **Faster iteration**: Results in < 1 hour instead of 10 hours

### Fair Comparison

Both experiments stop at **same convergence point**:
- Not biased by max iteration limit
- Comparable final performance
- Can measure efficiency (iterations to convergence)

### Automatic Monitoring

No need to manually check training:
- Auto-stops when done
- Saves final checkpoint
- Logs convergence achievement

---

## Summary

✅ **Both experiments have auto-stop at 90% convergence**
✅ **Identical convergence criteria** (fair comparison)
✅ **Saves compute time** (no over-training)
✅ **Logs convergence metrics** (for analysis)
✅ **Automatic checkpointing** (no manual intervention)

**Launch command**: `./launch_dual_experiments.sh`
**Dashboard**: http://localhost:8080

---

**Feature Status**: ✅ Implemented and tested
**Ready to launch**: Yes
