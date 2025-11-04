# Phase 1 Unified Convergence - Dashboard Guide

## Live Monitoring Dashboard

**URL:** http://localhost:8052
**Auto-refresh:** Every 5 seconds
**Status:** Real-time monitoring during training

**Note:** Phase 1 uses port 8052 (Phase 2 uses 8050)

---

## Dashboard Tabs

### 1. Overview Tab
**Purpose:** High-level training status at a glance

**Displays:**
- Current iteration count
- Training loss (latest)
- Validation loss (latest)
- Generalization gap (val_loss - train_loss)
- GPU utilization and memory (GPU 0)
- Training duration

### 2. Training Metrics Tab
**Purpose:** Detailed loss curves and convergence tracking

**Charts:**
- **Training Loss** over iterations
- **Validation Loss** over iterations
- **Generalization Gap**
- **Learning Rate** schedule

**Convergence Detection:**
- Plateau indicator (loss change < 1% over 500 iterations)
- Asymptote indicator (approaching 95% of estimated minimum)
- Estimated time to convergence

**Features:**
- Zoom/pan on any chart
- Hover for exact values
- Export charts as PNG

### 3. System Metrics Tab
**Purpose:** Hardware resource monitoring

**Charts:**
- GPU utilization (%) - GPU 0
- GPU memory usage (MB)
- CPU utilization (%)
- RAM usage (GB)

**Use Cases:**
- Ensure GPU is fully utilized
- Monitor for memory leaks
- Compare resource usage with Phase 2 (GPU 1)

### 4. Convergence Analysis Tab
**Purpose:** Track progress toward convergence

**Displays:**

#### Convergence Status Banner
```
🎯 Convergence Status: Approaching (92% of estimated asymptote)
```
- Green: Converged (stopped)
- Yellow: Approaching (>80%)
- Blue: Training (< 80%)

#### Convergence Metrics

1. **Loss Plateau Detection**
   - Window: 500 iterations
   - Threshold: < 1% change
   - Current: 0.8% change (close!)

2. **Asymptotic Approach**
   - Estimated asymptote: 3.421
   - Current val loss: 3.612
   - Progress: 92% of way there

3. **Validation Loss Statistics**
   - Mean (last 500): 3.615
   - Std dev: 0.042
   - Coefficient of variation: 1.2%

#### Loss Curve Analysis
- Linear regression on recent validation loss
- Estimated iterations to convergence
- Confidence interval

---

## Convergence vs Grokking

### Phase 1 (This Experiment) - Convergence Only

**Goal:** Train until loss plateaus or reaches asymptote
**Duration:** 1-2 days
**Stopping:** Early (as soon as converged)

**Metrics tracked:**
- Training loss
- Validation loss
- Loss plateau
- Asymptotic approach

**Does NOT track:**
- Grokking criteria
- Cross-modal transfer
- Near-grokking states

### Phase 2 (Comparison) - Extended Grokking

**Goal:** Train until grokking detected
**Duration:** 7-10 days
**Stopping:** When ≥3/5 grokking criteria met

**Additional metrics:**
- 5 grokking criteria
- Cross-modal transfer
- Criterion hit counts
- Near-grokking checkpoints

---

## Evaluation Frequency

| Metric | Interval | Overhead | Purpose |
|--------|----------|----------|---------|
| Training loss | Every iteration | 0% | Free (already computed) |
| Validation loss | Every 10 iterations | ~5% | Convergence detection |
| Convergence check | Every 10 iterations | ~1% | Plateau & asymptote |
| Checkpoint save | Every 500 iterations | ~0.2% | Model snapshots |

**Total overhead: ~6.2%** (lighter than Phase 2's 11.4%)

### Why Check Every 10 Iterations?

Convergence can happen quickly:
```
Iteration 4950: Val loss 3.650 (1.5% change)
Iteration 4960: Val loss 3.642 (0.9% change)
Iteration 4970: Val loss 3.638 (0.6% change) ← CONVERGED!
```

Checking every 100 iterations would delay stopping by ~100 iterations unnecessarily.

---

## Dashboard Access During Training

### Starting Dashboard (Automatic)
```bash
# Dashboard starts automatically with training
./launch_with_dashboard.sh
```

Output:
```
🚀 Starting dashboard on port 8052...
   Dashboard PID: 123456
   Dashboard URL: http://localhost:8052
```

### Stopping Dashboard
```bash
# Find dashboard PID
ps aux | grep live_monitor

# Kill dashboard
kill <PID>
```

### Restarting Dashboard (Training Still Running)
```bash
cd /home/todd/olympus/models/BDH
source venv/bin/activate

# Find most recent run
ls -t experiments/phase1_unified_convergence/runs/ | head -1

# Start dashboard
python -m src.utils.dashboard.live_monitor \
    --experiment phase1_unified_convergence/runs/<RUN_NAME> \
    --port 8052
```

---

## Convergence Detection Explained

### Criterion 1: Loss Plateau

**Definition:** Validation loss change < 1% over 500 iterations

**Formula:**
```python
recent_losses = last_500_iterations
oldest = recent_losses[0]
newest = recent_losses[-1]
change_pct = abs(newest - oldest) / oldest
converged = change_pct < 0.01 and newest <= oldest * 1.01
```

**Example:**
```
Iterations 4500-5000:
  Start: 3.650
  End:   3.638
  Change: 0.33% ← CONVERGED!
```

### Criterion 2: Asymptotic Approach

**Definition:** Current loss ≤ 95% of estimated asymptote

**Formula:**
```python
asymptote = percentile(last_1000_val_losses, 5)  # Bottom 5%
converged = current_val_loss <= asymptote * (1 / 0.95)
```

**Example:**
```
Estimated asymptote: 3.400 (bottom 5% of recent losses)
95% threshold: 3.579
Current loss: 3.550 ← CONVERGED!
```

**Why 95%?**
- Last 5% takes disproportionately long
- Diminishing returns for training time
- Reasonable baseline for Phase 2 comparison

---

## Expected Timeline

### Typical Convergence Pattern

```
Hours 0-6:   Rapid descent (loss: 6.0 → 4.5)
Hours 6-12:  Moderate descent (loss: 4.5 → 3.8)
Hours 12-24: Slow descent (loss: 3.8 → 3.6)
Hours 24-36: Plateau detection (loss: 3.6 → 3.58)
Hours 36:    CONVERGENCE DETECTED
```

**Expected duration: 1-2 days**

### Dashboard Milestones

**Day 1:**
- Morning: Loss ~4.5, gap large (~0.8)
- Evening: Loss ~3.8, gap shrinking (~0.4)

**Day 2:**
- Morning: Loss ~3.6, gap small (~0.15)
- Afternoon: **CONVERGENCE** (plateau or asymptote)

---

## Post-Convergence Workflow

### When Training Stops

Console output:
```
🎯 CONVERGENCE DETECTED: Loss plateau <1% over 500 iterations
  Stopping training at iteration 5280
💾 Final checkpoint saved: checkpoint_final.pt
```

Dashboard shows:
```
Status: ✅ Converged
Final loss: 3.582
Iterations: 5,280
Duration: 1.8 days
```

### Next Steps

1. **Download final model:**
   ```bash
   cp runs/convergence_*/checkpoints/checkpoint_final.pt ./
   ```

2. **Run benchmarks:**
   ```bash
   python benchmarks/evaluate_arc.py --checkpoint checkpoint_final.pt
   python benchmarks/evaluate_multimodal.py --checkpoint checkpoint_final.pt
   ```

3. **Compare to Phase 2:**
   - Wait for Phase 2 to complete (7-10 days)
   - Run same benchmarks on Phase 2 grokked model
   - Compare: convergence-only vs grokking
   - ROI analysis: Was extra 5-8 days worth it?

---

## Data & Checkpoints

### Metrics File
```
runs/<RUN_NAME>/metrics.jsonl
```

**Contains:**
- Training loss (every iteration)
- Validation loss (every 10 iterations)
- Convergence status
- System metrics

**Size:** ~500KB for typical 5K iteration run

### Checkpoints Saved

1. **Periodic:** `checkpoint_iter_500.pt`, `checkpoint_iter_1000.pt`, etc.
2. **Final:** `checkpoint_final.pt` (at convergence)

**Each checkpoint contains:**
- Model weights
- Optimizer state
- Iteration number
- Loss values
- Config dict

### Resuming Training

```bash
python train_convergence.py --resume runs/convergence_*/checkpoints/checkpoint_iter_2000.pt
```

Useful if training crashes before convergence.

---

## Troubleshooting

### Dashboard won't start
```bash
# Check if port 8052 is in use
lsof -i :8052

# Kill existing process
kill -9 <PID>

# Restart dashboard
python -m src.utils.dashboard.live_monitor \
    --experiment phase1_unified_convergence/runs/<RUN_NAME> \
    --port 8052
```

### Training not converging after 3 days

**Possible issues:**
1. Learning rate too high → Loss oscillating
2. Batch size too small → Noisy gradients
3. Dataset corrupted → Verify data loading

**Diagnosis:**
```bash
# Check if loss is decreasing
tail -100 runs/convergence_*/metrics.jsonl | jq -r '.val_loss'

# Look for oscillation pattern
python -c "import json; data=[json.loads(l) for l in open('metrics.jsonl')]; print([d['val_loss'] for d in data[-50:]])"
```

### Convergence detected too early

If you think training stopped prematurely:

```bash
# Resume training with stricter thresholds
python train_convergence.py \
    --resume runs/convergence_*/checkpoints/checkpoint_final.pt
```

Edit script to tighten thresholds:
```python
PLATEAU_THRESHOLD = 0.005  # Was 0.01 (1%)
ASYMPTOTE_RATIO = 0.98     # Was 0.95 (95%)
```

---

## Comparison with Phase 2

### Resource Usage

| Metric | Phase 1 (Convergence) | Phase 2 (Grokking) |
|--------|----------------------|-------------------|
| GPU | cuda:0 | cuda:1 |
| Port | 8052 | 8050 |
| Duration | 1-2 days | 7-10 days |
| Evaluation overhead | 6.2% | 11.4% |
| Checkpoint frequency | Every 500 iter | Every 500 iter + near-grokking |

### Dashboard Features

| Feature | Phase 1 | Phase 2 |
|---------|---------|---------|
| Training metrics | ✓ | ✓ |
| System metrics | ✓ | ✓ |
| Convergence detection | ✓ | ✓ |
| Grokking criteria | ✗ | ✓ |
| Criterion hit counts | ✗ | ✓ |
| Cross-modal metrics | ✗ | ✓ |
| Near-grokking alerts | ✗ | ✓ |

---

## Tips for Monitoring

### Daily Routine

**Morning check:**
1. Open http://localhost:8052
2. Check current iteration
3. Note validation loss trend
4. Estimate time to convergence

**Evening check:**
1. Compare morning vs evening loss
2. Check if gap is shrinking
3. Screenshot dashboard for records

### Screenshots for Records

```bash
# Capture convergence moment
firefox --screenshot http://localhost:8052/

# Save to docs
mv screenshot.png experiments/phase1_unified_convergence/docs/convergence_$(date +%Y%m%d).png
```

---

## Analysis Tools

### Quick Stats

```bash
# Count iterations
wc -l runs/convergence_*/metrics.jsonl

# Final loss
tail -1 runs/convergence_*/metrics.jsonl | jq -r '.val_loss'

# Average loss (last 100)
tail -100 runs/convergence_*/metrics.jsonl | jq -r '.val_loss' | awk '{sum+=$1} END {print sum/NR}'
```

### Plot in Python

```python
import json
import matplotlib.pyplot as plt

with open('runs/convergence_20251102/metrics.jsonl') as f:
    metrics = [json.loads(line) for line in f]

iterations = [m['iteration'] for m in metrics if 'val_loss' in m]
val_loss = [m['val_loss'] for m in metrics if 'val_loss' in m]

plt.plot(iterations, val_loss)
plt.xlabel('Iteration')
plt.ylabel('Validation Loss')
plt.title('Convergence Curve')
plt.savefig('convergence.png')
```

---

## Dataset Information

**Same dataset as Phase 2:**
- 239,205 total samples
- Uniform sampling (NO curriculum levels)
- Text: 45,000 samples (arithmetic, Python)
- Audio: 164,205 samples (ESC-50, LibriSpeech, phonetics)
- Image: 30,000 samples (COCO captions)

**Key difference from Phase 2:**
- Phase 1 stops at convergence (~5K iterations)
- Phase 2 continues to grokking (~50K+ iterations)
- Same data, different stopping criterion

This allows fair comparison: Does extended training improve performance?
