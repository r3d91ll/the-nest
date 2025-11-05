# Grokking as a Reusable Primitive

**Created**: 2025-11-05
**Status**: Design Phase
**Purpose**: Make grokking training a first-class, reusable primitive for ANY experiment

---

## Philosophy: "So Easy, Even a Developer Can Extend It"

Grokking should be a **primitive operation** like convergence training - not hardcoded into specific experiments.

**User Insight**:
> "This won't be the only time we will want to grok a model. Why not make it a reusable function we can use with ANY experiment? We train to 95% convergence by default, but then we could have a Grokking tab where you could select a snapshot from that experiment and start a new training run to grok it."

---

## Architecture Overview

### Primitives Defined

1. **Checkpoint** - Snapshot of model state at convergence
2. **Grokking Trainer** - Standalone training loop for grokking phase
3. **Grokking Detector** - 5-criteria monitoring system
4. **Dashboard Integration** - UI for launching and monitoring grokking runs

### Separation of Concerns

```
Phase 1: Convergence Training
  └─> Experiment trains to 95% convergence
  └─> Saves checkpoint_iter_N.pt
  └─> STOPS (default behavior)

Phase 2: Grokking Training (OPTIONAL, user-initiated)
  └─> User selects checkpoint via dashboard
  └─> Grokking trainer resumes from checkpoint
  └─> Monitors 5 criteria, auto-stops when ≥3/5 met
  └─> Saves checkpoint_grokked.pt
```

**Critical**: Grokking is a SEPARATE training phase, not part of initial convergence training.

---

## Implementation Design

### 1. Grokking Trainer Primitive

**File**: `src/training/grokking.py`

**Purpose**: Standalone training script that works with ANY checkpoint

**Interface**:
```python
from src.training.grokking import GrokkingTrainer

trainer = GrokkingTrainer(
    checkpoint_path="/path/to/checkpoint_iter_50000.pt",
    experiment_config="/path/to/config.json",
    output_dir="/path/to/runs/grokking_run/",
    thresholds=GrokkingThresholds(
        gap_threshold=0.05,
        drop_threshold=0.30,
        stability_threshold=0.02
    ),
    stop_score=3  # Stop when ≥3/5 criteria met
)

# Run grokking training
trainer.train(
    max_iters=100000,
    val_interval=10,  # Calculate val_loss every 10 iterations
    checkpoint_interval=500
)
```

**Key Features**:
- Loads checkpoint and restores model/optimizer state
- Reads original experiment's config.json for architecture
- Reuses original dataset/pedagogy (reads from config)
- Logs all 5 grokking criteria to metrics.jsonl
- Auto-stops when ≥3/5 criteria met
- Saves checkpoints: checkpoint_grokked.pt, near_grokking_score_2.pt, etc.

**Checkpoint-Agnostic Design**:
```python
def load_checkpoint(checkpoint_path: Path, config: Dict) -> Tuple[BDH, Optimizer, int]:
    """
    Load any BDH checkpoint regardless of architecture.

    Reads config.json to reconstruct model:
    - n_embd, n_layer, n_head from config
    - Creates model with correct architecture
    - Loads state_dict from checkpoint
    """
    model = BDH(
        n_embd=config['model']['n_embd'],
        n_layer=config['model']['n_layer'],
        n_head=config['model']['n_head'],
        vocab_size=config['model']['vocab_size']
    )

    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    start_iter = checkpoint['iteration']

    return model, optimizer, start_iter
```

### 2. Dashboard "Grokking" Tab

**File**: `src/utils/dashboard/pages/grokking.py`

**Purpose**: UI for browsing experiments, selecting checkpoints, launching grokking runs

**Layout**:

```
┌────────────────────────────────────────────────────────────┐
│ Grokking Training                                          │
├────────────────────────────────────────────────────────────┤
│                                                            │
│ Step 1: Select Experiment                                 │
│ ┌─────────────────────────────────────────────┐           │
│ │ [Dropdown] pedagogical_curriculum_control   │           │
│ └─────────────────────────────────────────────┘           │
│                                                            │
│ Step 2: Select Run                                        │
│ ┌─────────────────────────────────────────────┐           │
│ │ [Dropdown] run_20251104_143022              │           │
│ │            (95.2% converged, 50,000 iters)  │           │
│ └─────────────────────────────────────────────┘           │
│                                                            │
│ Step 3: Select Checkpoint                                 │
│ ┌─────────────────────────────────────────────┐           │
│ │ ○ checkpoint_iter_50000.pt (most recent)    │           │
│ │ ○ checkpoint_iter_45000.pt                  │           │
│ │ ○ checkpoint_iter_40000.pt                  │           │
│ └─────────────────────────────────────────────┘           │
│                                                            │
│ Step 4: Configure Thresholds                             │
│ ┌────────────────────┬────────────────────────┐           │
│ │ Gap Threshold      │ [0.05]                 │           │
│ │ Drop Threshold     │ [0.30]                 │           │
│ │ Stability CV       │ [0.02]                 │           │
│ │ Stop Score         │ [3/5]                  │           │
│ │ Max Iterations     │ [100000]               │           │
│ └────────────────────┴────────────────────────┘           │
│                                                            │
│ [ Start Grokking Training ]  [ Cancel ]                  │
│                                                            │
├────────────────────────────────────────────────────────────┤
│ Active Grokking Runs                                      │
├────────────────────────────────────────────────────────────┤
│ ┌────────────────────────────────────────────────────┐   │
│ │ ▶ grokking_from_iter50000_20251105_123456         │   │
│ │   Source: pedagogical_curriculum_control           │   │
│ │   Status: Running (iteration 1,234 / 100,000)      │   │
│ │   Score: 2/5 (Gap Collapse ✓, Sustained ✓)        │   │
│ │   [ View Live Monitoring ] [ Stop ]                │   │
│ └────────────────────────────────────────────────────┘   │
│                                                            │
│ ┌────────────────────────────────────────────────────┐   │
│ │ ✓ grokking_from_iter45000_20251105_093012         │   │
│ │   Source: L0-256_bottleneck_test                   │   │
│ │   Status: Completed (grokking detected!)           │   │
│ │   Score: 4/5 at iteration 23,456                   │   │
│ │   [ View Results ] [ Export Report ]               │   │
│ └────────────────────────────────────────────────────┘   │
└────────────────────────────────────────────────────────────┘
```

**Backend Logic**:
```python
@app.callback(
    Output('grokking-run-status', 'children'),
    Input('start-grokking-button', 'n_clicks'),
    State('experiment-dropdown', 'value'),
    State('run-dropdown', 'value'),
    State('checkpoint-dropdown', 'value'),
    State('gap-threshold', 'value'),
    State('drop-threshold', 'value'),
    State('stability-cv', 'value'),
    State('stop-score', 'value'),
)
def launch_grokking_training(n_clicks, experiment, run, checkpoint, gap, drop, cv, score):
    """Launch grokking training in background process."""

    # Construct paths
    checkpoint_path = Path(f"experiments/{experiment}/runs/{run}/checkpoints/{checkpoint}")
    config_path = Path(f"experiments/{experiment}/runs/{run}/config.json")

    # Create new run directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    grokking_run_dir = Path(f"experiments/{experiment}/runs/grokking_from_{checkpoint.split('.')[0]}_{timestamp}")
    grokking_run_dir.mkdir(parents=True, exist_ok=True)

    # Launch training script in background
    cmd = [
        "python", "-m", "src.training.grokking",
        "--checkpoint", str(checkpoint_path),
        "--config", str(config_path),
        "--output", str(grokking_run_dir),
        "--gap-threshold", str(gap),
        "--drop-threshold", str(drop),
        "--stability-cv", str(cv),
        "--stop-score", str(score),
        "--max-iters", "100000"
    ]

    # Run in background with nohup
    subprocess.Popen(cmd, stdout=open(grokking_run_dir / "training.log", 'w'), stderr=subprocess.STDOUT)

    return html.Div(f"✓ Grokking training launched: {grokking_run_dir.name}")
```

### 3. Live Monitoring Integration

**Dashboard Enhancement**: Add grokking visualization to experiment detail page

**When viewing a grokking run** (`runs/grokking_from_iter50000_*/`):
- Training Metrics tab: Standard loss/GPU charts
- **Grokking Metrics tab**: 5-criteria visualization
  - Grokking Score Banner (X/5)
  - 5 criterion status cards
  - Gap Collapse chart
  - Plateau → Drop chart
  - Sustained Improvement chart
  - Cross-Modal Transfer chart (if L3 metrics available)
  - Statistical Stability chart

**Detection**: Check if `config.json` has `"grokking": true` flag or if run directory name starts with `"grokking_"`

### 4. Grokking Metrics Module (Already Exists)

**File**: `src/utils/dashboard/components/grokking_metrics.py` ✅

**Already Implemented**:
- `GrokkingThresholds` dataclass
- `GrokkingMetricsVisualizer` class
- Detection functions:
  - `detect_gap_collapse()`
  - `detect_plateau_drop()`
  - `detect_sustained_improvement()`
  - `detect_cross_modal_transfer()`
  - `detect_statistical_stability()`

**Usage in Grokking Trainer**:
```python
from src.utils.dashboard.components.grokking_metrics import (
    detect_gap_collapse,
    detect_plateau_drop,
    detect_sustained_improvement,
    detect_statistical_stability,
    GrokkingThresholds
)

# In training loop (every 100 iterations)
if iter_num % 100 == 0 and len(val_loss_history) > 50:
    # Run detections
    criteria = {
        'gap_collapse': detect_gap_collapse(train_loss_history, val_loss_history, thresholds.gap_threshold),
        'plateau_drop': detect_plateau_drop(val_loss_history, thresholds.plateau_window, thresholds.drop_threshold)[0],
        'sustained_improvement': detect_sustained_improvement(val_loss_history, thresholds.trend_window)[0],
        'statistical_stability': detect_statistical_stability(val_loss_history, thresholds.stability_window, thresholds.stability_threshold)[0]
    }

    score = sum(criteria.values())

    # Log to metrics.jsonl
    metrics_logger.log(
        iteration=iter_num,
        train_loss=train_loss,
        val_loss=val_loss,
        grokking_criteria=criteria,
        grokking_score=score
    )

    # Check stopping condition
    if score >= stop_score:
        print(f"\n🎉 GROKKING DETECTED! Score: {score}/{len(criteria)}")
        break
```

---

## File Structure

```
BDH/
├── src/
│   ├── training/
│   │   ├── __init__.py
│   │   ├── convergence.py          # Convergence training (existing)
│   │   ├── grokking.py             # NEW: Grokking training primitive
│   │   └── metrics.py              # Metrics logging utilities
│   │
│   └── utils/
│       └── dashboard/
│           ├── pages/
│           │   ├── grokking.py     # NEW: Grokking tab UI
│           │   └── ...
│           └── components/
│               ├── grokking_metrics.py  # EXISTS: Detection + visualization
│               └── ...
│
├── experiments/
│   └── {experiment_name}/
│       └── runs/
│           ├── run_20251104_143022/          # Original convergence run
│           │   ├── config.json
│           │   ├── metrics.jsonl
│           │   └── checkpoints/
│           │       ├── checkpoint_iter_50000.pt
│           │       └── ...
│           │
│           └── grokking_from_iter50000_20251105_123456/  # NEW: Grokking run
│               ├── config.json               # Copied from parent + grokking flags
│               ├── metrics.jsonl             # NEW metrics with grokking_score
│               ├── training.log
│               └── checkpoints/
│                   ├── checkpoint_grokked.pt
│                   └── near_grokking_score_2.pt
```

---

## Usage Example

### Scenario: Grokking a Converged Model

**Step 1**: Train to convergence (existing workflow)
```bash
cd experiments/pedagogical_curriculum_control
source ../../venv/bin/activate
python code/train.py --clean-start
# Trains to 95% convergence, saves checkpoint_iter_50000.pt
```

**Step 2**: Launch grokking training (NEW workflow)

**Option A - Dashboard (preferred)**:
1. Open dashboard: `python -m src.utils.dashboard.app --port 8080`
2. Navigate to "Grokking" tab
3. Select experiment: `pedagogical_curriculum_control`
4. Select run: `run_20251104_143022`
5. Select checkpoint: `checkpoint_iter_50000.pt`
6. Configure thresholds (or use defaults)
7. Click "Start Grokking Training"
8. View live monitoring on "Grokking Metrics" tab

**Option B - Command Line**:
```bash
python -m src.training.grokking \
    --checkpoint experiments/pedagogical_curriculum_control/runs/run_20251104_143022/checkpoints/checkpoint_iter_50000.pt \
    --config experiments/pedagogical_curriculum_control/runs/run_20251104_143022/config.json \
    --output experiments/pedagogical_curriculum_control/runs/grokking_from_iter50000_20251105_123456 \
    --gap-threshold 0.05 \
    --drop-threshold 0.30 \
    --stability-cv 0.02 \
    --stop-score 3 \
    --max-iters 100000
```

**Step 3**: Monitor progress
```bash
# View training log
tail -f experiments/pedagogical_curriculum_control/runs/grokking_from_iter50000_20251105_123456/training.log

# View metrics in dashboard
# Navigate to experiment detail page → Grokking Metrics tab
```

**Step 4**: Training auto-stops when ≥3/5 criteria met
```
🎉 GROKKING DETECTED! Score: 4/5
Criteria met:
  ✓ Gap Collapse (0.03 < 0.05)
  ✓ Plateau → Drop (35% drop detected)
  ✓ Sustained Improvement (slope: -0.02, R²: 0.72)
  ○ Cross-Modal Transfer (N/A - no L3 metrics)
  ✓ Statistical Stability (CV: 0.015 < 0.02)

Saved: checkpoint_grokked.pt
```

---

## Configuration Format

**Grokking Run `config.json`**:
```json
{
  "experiment": "pedagogical_curriculum_control",
  "parent_run": "run_20251104_143022",
  "parent_checkpoint": "checkpoint_iter_50000.pt",
  "grokking": true,
  "grokking_config": {
    "gap_threshold": 0.05,
    "drop_threshold": 0.30,
    "stability_threshold": 0.02,
    "stop_score": 3,
    "max_iters": 100000
  },
  "model": {
    "n_embd": 1024,
    "n_layer": 12,
    "n_head": 16,
    "vocab_size": 256
  },
  "pedagogy": "pedagogical_curriculum",
  "batch_size": 1,
  "block_size": 1024,
  "learning_rate": 0.0001
}
```

---

## Benefits of This Architecture

1. **Reusable Primitive**: Works with ANY experiment/checkpoint
2. **Clean Separation**: Convergence and grokking are distinct phases
3. **Dashboard Integration**: One-click grokking from UI
4. **No Code Changes**: Original experiments unchanged
5. **Retrospective Analysis**: Can grok old checkpoints anytime
6. **Experimentation**: Easy to test different thresholds/stop scores
7. **Lineage Tracking**: Grokking runs linked to parent run

---

## Implementation Checklist

### Phase 1: Core Grokking Trainer
- [ ] Create `src/training/grokking.py`
  - [ ] Checkpoint loading (architecture-agnostic)
  - [ ] Dataset/pedagogy reconstruction from config
  - [ ] Training loop with val_loss calculation
  - [ ] Grokking detection every 100 iterations
  - [ ] Auto-stopping when ≥3/5 criteria met
  - [ ] Metrics logging (JSONL with grokking_score)
  - [ ] Checkpoint saving (grokked, near-grokking)
- [ ] Add CLI interface with argparse
- [ ] Test with existing checkpoint

### Phase 2: Dashboard Integration
- [ ] Create `src/utils/dashboard/pages/grokking.py`
  - [ ] Experiment selector dropdown
  - [ ] Run selector dropdown
  - [ ] Checkpoint selector (list .pt files)
  - [ ] Threshold configuration form
  - [ ] "Start Grokking Training" button
  - [ ] Active runs status panel
- [ ] Add "Grokking" tab to main dashboard nav
- [ ] Backend callback to launch grokking training
- [ ] Process management (track PIDs, status)

### Phase 3: Visualization
- [ ] Detect grokking runs in experiment detail page
- [ ] Add "Grokking Metrics" tab to experiment detail
- [ ] Integrate `GrokkingMetricsVisualizer` components
- [ ] Show 5-criteria dashboard with live updates
- [ ] Export grokking report (PDF/JSON)

### Phase 4: Testing & Documentation
- [ ] Test with 6-layer model (GSM8K checkpoint)
- [ ] Test with 12-layer model (pedagogical checkpoint)
- [ ] Document workflow in CLAUDE.md
- [ ] Add example to README.md
- [ ] Create screencast/tutorial

---

## Future Enhancements

1. **Multi-Checkpoint Grokking**: Launch grokking from multiple checkpoints simultaneously
2. **Hyperparameter Search**: Grid search over threshold values
3. **Curriculum Adjustment**: Optionally change pedagogy during grokking phase
4. **Learning Rate Scheduling**: Experiment with LR decay during grokking
5. **Early Stopping Override**: Manual intervention to extend training past 3/5 threshold
6. **Grokking Report Export**: PDF summary with all visualizations

---

## Next Steps

**Immediate**: Implement `src/training/grokking.py` with CLI interface

**Then**: Add dashboard UI for launching grokking runs

**Finally**: Integrate visualization and test end-to-end
