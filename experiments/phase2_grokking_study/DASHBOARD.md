# Phase 2 Grokking Study - Dashboard Guide

## Live Monitoring Dashboard

**URL:** http://localhost:8050
**Auto-refresh:** Every 5 seconds
**Status:** Real-time monitoring during training

---

## Dashboard Tabs

### 1. Overview Tab
**Purpose:** High-level training status at a glance

**Displays:**
- Current iteration count
- Training loss (latest)
- Validation loss (latest)
- Generalization gap (val_loss - train_loss)
- GPU utilization and memory
- Training duration

### 2. Training Metrics Tab
**Purpose:** Detailed loss curves and convergence tracking

**Charts:**
- **Training Loss** over iterations
- **Validation Loss** over iterations
- **Generalization Gap** (how far from grokking)
- **Learning Rate** schedule

**Features:**
- Zoom/pan on any chart
- Hover for exact values
- Export charts as PNG

### 3. System Metrics Tab
**Purpose:** Hardware resource monitoring

**Charts:**
- GPU utilization (%)
- GPU memory usage (MB)
- CPU utilization (%)
- RAM usage (GB)

**Use Cases:**
- Ensure GPU is fully utilized
- Monitor for memory leaks
- Track system health during long runs

### 4. Grokking Metrics Tab ⭐
**Purpose:** Track grokking criteria and near-grokking states

**Displays:**

#### Grokking Score Banner
```
🎯 Current Grokking Score: 2/5 criteria met
```
- Green: ≥3/5 (grokking detected!)
- Yellow: 2/5 (near-grokking)
- Gray: 0-1/5 (not grokking)

#### Criterion Hit Counts (Lifetime) 📈
Shows how many times EACH criterion was met across ALL checks:

```
┌─────────────┬──────────────┬──────────────┬──────────────┬─────────────────────┐
│     47      │      23      │      12      │       0      │          3          │
│ Gap Collapse│ Plateau→Drop │  Sustained   │ Cross-Modal  │ Statistical Stability│
└─────────────┴──────────────┴──────────────┴──────────────┴─────────────────────┘
```

**Color coding:**
- 🟢 Green numbers = Criterion has been met (>0 hits)
- ⚫ Gray numbers = Never met (0 hits)

**Strategic insights:**
- "Gap Collapse: 50, Cross-Modal: 0" → Cross-modal is blocking
- "All criteria: 10-20" → Alignment happening, grokking imminent
- "Sustained: 100, others: 0" → Only one criterion stable

#### Individual Criterion Status Cards

Each criterion shows:
- ✓ or ○ (met or not met currently)
- Description of threshold
- Current value (if applicable)

**5 Grokking Criteria:**

1. **Gap Collapse**
   - Target: val_loss - train_loss < 0.05
   - Shows current gap value

2. **Plateau → Drop**
   - Target: >30% sudden drop after plateau
   - Visual indicator of plateau/drop events

3. **Sustained Improvement**
   - Target: R² > 0.5 on recent trend
   - Shows slope and R² value

4. **Cross-Modal Transfer** ⭐
   - Target: All modalities (text, audio, image) improving
   - Shows loss for each modality
   - Green when ALL are decreasing

5. **Statistical Stability**
   - Target: Coefficient of variation < 0.02
   - Shows current CV value

#### Grokking Criteria Timeline
Chart showing which criteria were met over time

---

## Retrospective Grokking Analysis

### Problem: Missing Grokking Windows

Grokking might happen with different criteria aligning at different times:
- Iteration 1000: Gap Collapse + Plateau Drop ✓✓
- Iteration 1050: Gap Collapse + Cross-Modal ✓✓
- **Never catch all 3+ together!**

### Solution: Individual Criterion Tracking

Every 10 iterations, ALL 5 criteria are logged individually:

```json
{
  "iteration": 1000,
  "grokking_score": 2,
  "grok_gap_collapse": true,
  "grok_plateau_drop": true,
  "grok_sustained_improvement": false,
  "grok_cross_modal_transfer": false,
  "grok_statistical_stability": false
}
```

### Near-Grokking Checkpoints

When 2+ criteria are met (but < 3 needed for stopping):
- **Console alert:** `⚠️ NEAR-GROKKING: 2/5 criteria met: gap_collapse, plateau_drop`
- **Auto-save checkpoint:** `near_grokking_iter_1000_score_2.pt`
- **Purpose:** Restart from promising states if full grokking is missed

### Retrospective Analysis Workflow

```bash
# After training completes without hitting 3/5 threshold

# 1. Find all near-grokking states
grep "NEAR-GROKKING" runs/grokking_*/training.log

# 2. Analyze hit count patterns in dashboard
# Look for criteria that frequently align (e.g., Gap + Sustained both ~40 hits)

# 3. Query metrics file for specific patterns
jq 'select(.grokking_score >= 2)' runs/grokking_*/metrics.jsonl

# 4. Find best checkpoint
ls runs/grokking_*/checkpoints/near_grokking_*

# 5. Restart from promising checkpoint
python train_grokking.py --resume runs/grokking_*/checkpoints/near_grokking_iter_5000_score_2.pt
```

---

## Dashboard Access During Training

### Starting Dashboard (Automatic)
```bash
# Dashboard starts automatically with training
./launch_with_dashboard.sh
```

Output:
```
🚀 Starting dashboard on port 8050...
   Dashboard PID: 123456
   Dashboard URL: http://localhost:8050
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
ls -t experiments/phase2_grokking_study/runs/ | head -1

# Start dashboard
python -m src.utils.dashboard.live_monitor \
    --experiment phase2_grokking_study/runs/<RUN_NAME> \
    --port 8050
```

---

## Evaluation Frequency

**Critical for catching grokking in narrow windows:**

| Metric | Interval | Overhead | Purpose |
|--------|----------|----------|---------|
| Training loss | Every iteration | 0% | Free (already computed) |
| Validation loss | Every 10 iterations | ~5% | Cheap grokking criteria |
| Grokking criteria | Every 10 iterations | ~5% | Gap, plateau, trend, stability |
| Cross-modal metrics | Every 50 iterations | ~1.2% | Expensive (3 modality evals) |
| Checkpoint save | Every 500 iterations | ~0.2% | Disk I/O |

**Total overhead: ~11.4%** (acceptable for 7-10 day runs)

### Why Check Every 10 Iterations?

Grokking can happen in a **20-30 iteration window**. Checking every 100 iterations (old approach) risks missing it:

```
Iteration 980:  Score 1/5
Iteration 990:  Score 1/5
Iteration 1000: Score 3/5  ← GROKKING! (caught)
Iteration 1010: Score 2/5  ← Already past window
```

vs checking every 100:
```
Iteration 900:  Score 1/5
[window missed]
Iteration 1000: Score 2/5  ← MISSED grokking window
```

---

## Cross-Modal Metrics Explained

**What are they?**
Measure loss separately for each modality (text, audio, image)

**Why important?**
True grokking = ALL modalities improving together (not just memorizing each separately)

**Detection logic:**
- Early training: Text improves, but audio/image stuck → No transfer
- **Grokking:** All modalities improve simultaneously → Transfer working!

**Dashboard display:**
```
Cross-Modal Transfer: ✓
  Text:  3.215 ↓
  Audio: 4.102 ↓
  Image: 3.891 ↓
```

**Logged every 50 iterations:**
```json
{
  "iteration": 1000,
  "l3_text": 3.215,
  "l3_audio": 4.102,
  "l3_image": 3.891
}
```

---

## Tips for Monitoring Multi-Day Runs

### Daily Checks
1. **Morning:** Check dashboard for overnight progress
2. **Criterion hit counts:** Are any new criteria being met?
3. **Cross-modal metrics:** Are all modalities improving?
4. **Near-grokking alerts:** Any checkpoints saved?

### Weekly Analysis
1. **Download metrics:** `scp metrics.jsonl local/`
2. **Analyze trends:** Which criteria are "close"?
3. **Restart decisions:** Should we resume from a near-grokking checkpoint?

### Dashboard Screenshots
```bash
# Capture dashboard state
firefox --screenshot http://localhost:8050/
```

Save screenshots in `docs/` for experiment records.

---

## Troubleshooting

### Dashboard won't start
```bash
# Check if port 8050 is in use
lsof -i :8050

# Kill existing process
kill -9 <PID>

# Restart dashboard
python -m src.utils.dashboard.live_monitor \
    --experiment phase2_grokking_study/runs/<RUN_NAME> \
    --port 8050
```

### Dashboard shows no data
```bash
# Check metrics file exists and has data
ls -lh runs/grokking_*/metrics.jsonl
tail runs/grokking_*/metrics.jsonl
```

### Grokking tab shows "Not Available"
- This is normal early in training
- Grokking criteria are computed every 10 iterations
- Wait for ~100 iterations before criteria appear

---

## Data Persistence

All metrics are logged to:
```
runs/<RUN_NAME>/metrics.jsonl
```

**Format:** One JSON object per line (JSONL)

**Size:** ~1KB per iteration → ~10MB for 10K iterations

**Retention:** Keep forever (needed for publications)

**Backup:**
```bash
# Compress for storage
gzip runs/grokking_*/metrics.jsonl

# Decompress for analysis
gunzip metrics.jsonl.gz
```

---

## Integration with Analysis Tools

### Jupyter Notebook
```python
import json
import pandas as pd

# Load metrics
with open('runs/grokking_20251102/metrics.jsonl') as f:
    metrics = [json.loads(line) for line in f]

df = pd.DataFrame(metrics)

# Plot hit counts over time
df[[c for c in df.columns if c.startswith('grok_')]].sum().plot(kind='bar')
```

### Command-line Analysis
```bash
# Count total hits per criterion
jq -r 'select(.grok_gap_collapse) | .iteration' metrics.jsonl | wc -l

# Find iterations where score >= 2
jq -r 'select(.grokking_score >= 2) | .iteration' metrics.jsonl
```
