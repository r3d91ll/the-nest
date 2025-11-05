# BDH Codebase Structure

**Last Updated**: 2025-11-04
**Status**: Active research with "primitives first" architecture
**Repository**: `/home/todd/olympus/models/BDH/`

---

## Philosophy: Primitives First

The BDH codebase follows a **"Layer 0 Brainstem"** approach to software architecture:

> Just as all information must flow through 256 center neurons at Layer 0,
> all features must flow through well-defined primitives in `src/`.

**Design Principles**:
1. **Define primitives correctly NOW** - Going back means a complete redo
2. **No bypass allowed** - All features flow through defined primitives
3. **Compositional growth only** - New features = combining existing primitives
4. **Plan for expansion** - Immediate steps prepare for future growth

---

## Directory Structure

```
BDH/
├── bdh.py                           # Core model (6 layers × 256D × 4 heads, ~25M params)
├── README.md                        # Project overview
├── CLAUDE.md                        # AI assistant instructions
├── LICENSE.md                       # License
│
├── src/                             # 🦴 REUSABLE PRIMITIVES
│   ├── models/
│   │   ├── bdh_instrumented.py      # InstrumentedBDH with state capture
│   │   └── hebbian_memory_prototype.py
│   │
│   ├── data/                        # 🆕 Dataset loaders
│   │   ├── phase3_dataset.py        # PostgreSQL curriculum loader
│   │   └── __init__.py
│   │
│   ├── training/                    # 🆕 Training infrastructure
│   │   ├── checkpointing.py         # CheckpointManager (save/load/auto-cleanup)
│   │   ├── convergence.py           # ConvergenceTracker (moving average, auto-stop)
│   │   ├── metrics.py               # MetricsLogger (JSONL logging)
│   │   └── __init__.py
│   │
│   ├── analysis/                    # 🆕 Analysis tools
│   │   ├── checkpoint_inspector.py  # Reusable checkpoint analyzer
│   │   └── analyze_conveyance.py
│   │
│   ├── data_prep/                   # Dataset preparation
│   │   ├── prepare_arc_dataset.py
│   │   ├── prepare_gsm8k_dataset.py
│   │   ├── prepare_math_dataset.py
│   │   ├── generate_arithmetic_simple.py
│   │   └── generate_math_undergrad.py
│   │
│   └── utils/                       # Utilities
│       ├── experiment_utils.py      # Clean-start, README generation
│       ├── pedagogy_schema.py
│       └── dashboard/               # 🆕 Centralized monitoring
│           ├── gallery.py           # Port 8080 - All experiments hub
│           ├── live_monitor.py      # Port 8050 - Per-experiment monitor
│           ├── app.py               # Dashboard app
│           └── components/          # Reusable components
│               ├── experiment_config.py    # Dynamic config loader
│               ├── live_metrics.py         # Metrics charts
│               ├── live_viz_3d.py          # 3D visualizations
│               └── checkpoint_analyzer.py
│
├── experiments/                     # Experiment outputs
│   └── layer0_control_study/        # 🆕 Active experiment (cleaned up)
│       ├── README.md                # Experiment design
│       ├── configs/                 # YAML configuration files
│       │   ├── baseline.yaml        # No Layer 0 constraint
│       │   └── 256limited.yaml      # 256 neuron constraint
│       ├── run_experiment.py        # 🆕 Minimal runner (uses src/ primitives)
│       └── runs/                    # Training outputs
│           ├── layer0_case_study_baseline/
│           │   ├── config.json
│           │   ├── metrics.jsonl
│           │   ├── README.md
│           │   └── checkpoints/
│           └── layer0_case_study_256Limited/
│               └── (same structure)
│
├── training-datasets/               # Data (gitignored)
│   ├── bdh_comprehensive_curriculum.db    # PostgreSQL
│   ├── comprehensive_iteration_order.json
│   └── build_comprehensive_curriculum.py
│
├── docs/                            # 🆕 Documentation hub
│   ├── README.md                    # Documentation index
│   ├── architecture/
│   │   ├── TRAINING_PIPELINE_ARCHITECTURE.md
│   │   ├── EXPERIMENT_DASHBOARD_ARCHITECTURE.md
│   │   ├── CODEBASE_STRUCTURE.md     # This file
│   │   ├── LAYER0_PRIMITIVE_CONSTRAINT.md
│   │   └── LAYERED_GROKKING_STRATEGY.md
│   └── research/
│       ├── PHASE1_PRIMITIVE_ANALYSIS_RESULTS.md
│       ├── PHASE2_PARTIAL_GROKKING_COMPARISON.md
│       ├── CROSSMODAL_ANALYSIS.md
│       └── ARCHITECTURE_VERIFICATION_REPORT.md
│
├── tests/                           # 🆕 Test suite
│   ├── test_bdh.py
│   ├── test_dashboard_charts.py
│   └── test_layer0_constraint.py
│
└── venv/                            # Python environment

```

---

## Key Changes (2025-11-04 Refactor)

### ✅ **What Changed**

1. **Created Reusable Primitives** (`src/`):
   - `src/data/phase3_dataset.py` - Dataset loading
   - `src/training/checkpointing.py` - Checkpoint management
   - `src/training/convergence.py` - Convergence tracking
   - `src/training/metrics.py` - Metrics logging
   - `src/analysis/checkpoint_inspector.py` - Checkpoint analysis

2. **Cleaned Experiment Structure**:
   - Experiments now use YAML configs + minimal runner
   - All logic delegated to `src/` primitives
   - No more 500+ line experiment scripts

3. **Organized Documentation**:
   - Created `docs/` hierarchy (architecture, research)
   - Moved all docs from root to proper locations
   - Only 3 essential docs in root: README, CLAUDE, LICENSE

4. **Archived Obsolete Code**:
   - Moved scattered analysis scripts to `/olympus/Acheron/`
   - Moved old experiments to Acheron
   - Kept only active `layer0_control_study/`

### ❌ **What Was Removed**

**From BDH Root**:
- 6 one-off analysis scripts (`analyze_*.py`, `quick_*.py`) → Acheron
- 1 obsolete training script (`train.py`) → Acheron
- 9 documentation files → `docs/architecture/` or `docs/research/`

**From experiments/**:
- All old experiments → Acheron (for reference)
- Only `layer0_control_study/` remains active

---

## Primitive Architecture

### Core Primitives (src/)

**Dataset Loading** (`src/data/`):
```python
from src.data import Phase3Dataset

dataset = Phase3Dataset(
    db_name='bdh_comprehensive_curriculum',
    iteration_order_file='path/to/order.json',
    cache_in_memory=True
)
```

**Training Infrastructure** (`src/training/`):
```python
from src.training import CheckpointManager, ConvergenceTracker, MetricsLogger

checkpoint_mgr = CheckpointManager(output_dir, keep_interval=1000)
convergence = ConvergenceTracker(threshold=0.95)
metrics = MetricsLogger(output_dir)

# Training loop
for iteration in range(max_iters):
    loss = train_step()
    converged, pct = convergence.update(loss, iteration)
    metrics.log(iteration, loss, lr, convergence_pct=pct)

    if iteration % 1000 == 0:
        checkpoint_mgr.save(model, optimizer, iteration, loss)

    if converged:
        break
```

**Checkpoint Analysis** (`src/analysis/`):
```python
from src.analysis.checkpoint_inspector import CheckpointInspector

inspector = CheckpointInspector("checkpoint.pt")
inspector.print_layer_summary(layer_idx=6)
inspector.export_summary("summary.json")
```

### Experiment Structure

**Minimal experiment runner** using primitives:

```python
#!/usr/bin/env python3
# experiments/my_experiment/run_experiment.py

import yaml
from pathlib import Path
from src.data import Phase3Dataset
from src.training import CheckpointManager, ConvergenceTracker, MetricsLogger
from src.models.bdh_instrumented import InstrumentedBDH, BDHConfig

# Load config
config = yaml.safe_load(open('configs/my_config.yaml'))

# Create primitives
dataset = Phase3Dataset(**config['dataset'])
model = InstrumentedBDH(BDHConfig(**config['model']))
checkpoint_mgr = CheckpointManager(output_dir)
convergence = ConvergenceTracker(**config['convergence'])
metrics = MetricsLogger(output_dir)

# Train (all logic in primitives!)
for iteration in train_loop:
    loss = train_step()
    converged, pct = convergence.update(loss, iteration)
    metrics.log(iteration, loss, lr, convergence_pct=pct)
    checkpoint_mgr.save(model, optimizer, iteration, loss)
    if converged: break
```

**Total**: ~50 lines instead of 500+

---

## File Organization Rules

### What Goes Where

**`src/`** - Reusable code that could be used by ANY experiment:
- Dataset loaders
- Training utilities
- Analysis tools
- Dashboard components

**`experiments/`** - Experiment-specific code:
- Experiment config (YAML)
- Minimal runner script (orchestrates src/ primitives)
- README documenting hypothesis and design

**`docs/`** - Documentation:
- `architecture/` - System design
- `research/` - Findings and results
- Root docs - Essential info only

**`tests/`** - Test suite:
- Unit tests
- Integration tests
- Validation scripts

**`training-datasets/`** - Data:
- Corpus files
- Database builders
- Iteration orders

### What NOT to Do

❌ **Don't** duplicate code between experiments
✅ **Do** extract to `src/` and import

❌ **Don't** write 500+ line experiment scripts
✅ **Do** write minimal runners using primitives

❌ **Don't** put documentation in random places
✅ **Do** follow `docs/` hierarchy

❌ **Don't** keep one-off analysis scripts in root
✅ **Do** create reusable tools in `src/analysis/`

---

## Current Active Work

**Primary Experiment**: `experiments/layer0_control_study/`

**Hypothesis**: Layer 0 constraint (256 neurons) improves learning vs unconstrained baseline

**Configuration**:
- Dataset: `bdh_comprehensive_curriculum` (67,575 samples, 50.11 MB)
- Two conditions: baseline (no constraint) vs 256limited (random top-k)
- Convergence: 95% threshold
- Checkpoints: Every 1000 iterations (auto-cleanup)

**Dashboard**: Gallery dashboard on port 8080 shows all experiments

---

## Dependencies

**Core**:
- `torch` - PyTorch
- `numpy` - Numerical computing
- `psycopg2` - PostgreSQL
- `pyyaml` - YAML configs

**Dashboard**:
- `dash` - Web dashboard
- `dash-bootstrap-components` - UI components
- `plotly` - Interactive plots
- `psutil` - System metrics

**Install**:
```bash
cd /home/todd/olympus/models/BDH
python -m venv venv
source venv/bin/activate
pip install torch numpy psycopg2 pyyaml dash dash-bootstrap-components plotly psutil
```

---

## Quick Start

```bash
# 1. Setup
cd /home/todd/olympus/models/BDH
source venv/bin/activate

# 2. Run experiment
python experiments/layer0_control_study/run_experiment.py \
    --config experiments/layer0_control_study/configs/baseline.yaml \
    --clean-start

# 3. Monitor (separate terminal)
python -m src.utils.dashboard.gallery --port 8080
# Open http://localhost:8080
```

---

## Historical Context

**Before Refactor** (scattered mess):
- 13 markdown files in root
- 8 one-off scripts in root
- Duplicated code across experiments
- 500+ line training scripts

**After Refactor** (clean primitives):
- 3 essential docs in root
- Reusable primitives in `src/`
- Minimal experiment runners (~50 lines)
- Organized documentation in `docs/`

This reflects the same "Layer 0 Brainstem" philosophy applied to code architecture:
define correct primitives once, everything else composes naturally.
