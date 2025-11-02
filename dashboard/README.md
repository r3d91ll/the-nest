# BDH Modular Dashboard Infrastructure

Centralized, reusable dashboard infrastructure for experiment monitoring and visualization across all BDH experiments.

## Architecture

```
dashboard/
├── __init__.py                 # Package initialization
├── gallery.py                  # Port 8051 - Browse ALL experiments
├── live_monitor.py             # Port 8050 - Live training template
├── components/
│   ├── __init__.py
│   ├── experiment_card.py      # Reusable experiment card component
│   ├── live_metrics.py         # Real-time metrics monitoring
│   └── layer_viz.py            # Layer-by-layer visualizations
└── README.md                   # This file
```

## Two Dashboards

### 1. Gallery Dashboard (Port 8051)

**Purpose**: Browse ALL experiments across the entire BDH project

**Features**:
- Automatic experiment discovery
- Display results, figures, and READMEs
- Easy navigation between experiments
- Links to live monitor for active experiments

**Usage**:
```bash
cd /home/todd/olympus/models/BDH/dashboard
source ../venv/bin/activate
python gallery.py

# Custom port
python gallery.py --port 8051

# Debug mode
python gallery.py --debug
```

**URL**: http://localhost:8051

### 2. Live Monitor (Port 8050)

**Purpose**: Real-time training monitoring for ANY experiment

**Features**:
- Real-time training metrics (loss, iteration, level)
- System monitoring (GPU, CPU, RAM)
- Cross-modal alignment tracking
- Curriculum level progression
- Layer-by-layer visualizations
- README display

**Usage**:
```bash
cd /home/todd/olympus/models/BDH/dashboard
source ../venv/bin/activate

# Monitor specific experiment
python live_monitor.py --experiment phase1_text_enrichment/liberal_education_20251101_223206

# Auto-discover latest experiment
python live_monitor.py --auto

# Custom port
python live_monitor.py --experiment my_experiment --port 8050
```

**URL**: http://localhost:8050

## Reusable Components

### experiment_card.py

Create experiment cards for the gallery dashboard.

```python
from dashboard.components import create_experiment_card, find_experiment_runs

# Find all experiments
experiments = find_experiment_runs(Path("experiments"))

# Create card for an experiment
card = create_experiment_card(
    exp_name="phase1_text_enrichment/liberal_education_20251101_223206",
    exp_path=Path("experiments/phase1_text_enrichment/runs/liberal_education_20251101_223206"),
    live_monitor_url="http://localhost:8050"  # Optional
)
```

**Features**:
- Automatic README/ANALYSIS.md display
- Training history charts (history.json or metrics.jsonl)
- Visualization discovery and display
- Configuration details
- Links to live monitor

### live_metrics.py

Real-time metrics monitoring.

```python
from dashboard.components import LiveMetricsMonitor

# Initialize monitor
monitor = LiveMetricsMonitor(Path("experiments/my_experiment/runs/run_123/metrics.jsonl"))

# Get latest metrics
all_metrics, latest = monitor.get_latest_metrics()

# Create charts
from dashboard.components.live_metrics import (
    create_loss_curve,
    create_gpu_memory_chart,
    create_system_resources_chart,
    create_cross_modal_alignment_chart,
    create_level_progression_chart
)

fig = create_loss_curve(all_metrics)
```

**Metrics Format** (JSONL):
```json
{"timestamp": 1762054332.0, "iteration": 0, "loss": 5.58, "current_level": 0, "gpu_util": 100.0, "gpu_mem_used": 22518.0, "gpu_mem_total": 46068.0, "cpu_percent": 4.3, "ram_percent": 31.4}
{"timestamp": 1762054400.0, "iteration": 100, "loss": 0.017, "current_level": 0, "gpu_util": 100.0, "gpu_mem_used": 22518.0, "gpu_mem_total": 46068.0, "cpu_percent": 3.4, "ram_percent": 30.8}
```

### layer_viz.py

Layer-by-layer visualizations (placeholder for future implementation).

```python
from dashboard.components import create_layer_visualization

# Create layer visualization
fig = create_layer_visualization(layer_data)
```

## Integration Guide

### For Training Scripts

To integrate your experiment with the dashboard infrastructure:

1. **Log metrics to JSONL**:

```python
import json
import time
from pathlib import Path

metrics_file = Path("runs/my_run/metrics.jsonl")

def log_metrics(iteration, loss, **kwargs):
    metrics = {
        'timestamp': time.time(),
        'iteration': iteration,
        'loss': loss,
        **kwargs
    }
    with open(metrics_file, 'a') as f:
        f.write(json.dumps(metrics) + '\n')

# During training
log_metrics(0, 5.58, current_level=0, gpu_util=100.0, gpu_mem_used=22518.0)
```

2. **Create README.md** in your experiment directory:

```markdown
# My Experiment

Description of what this experiment does.

## Results

Key findings...
```

3. **Save visualizations** to `runs/{run_name}/figures/` or `runs/{run_name}/visualizations/`

4. **Launch dashboards**:

```bash
# Terminal 1: Gallery
cd /home/todd/olympus/models/BDH/dashboard
source ../venv/bin/activate
python gallery.py

# Terminal 2: Live Monitor
python live_monitor.py --auto
```

### Expected Directory Structure

```
experiments/
├── my_experiment/
│   ├── README.md               # Experiment documentation
│   ├── runs/
│   │   ├── run_20251101_123456/
│   │   │   ├── metrics.jsonl   # Live metrics
│   │   │   ├── history.json    # Training history (optional)
│   │   │   ├── results.json    # Final results (optional)
│   │   │   ├── config.json     # Configuration (optional)
│   │   │   ├── ANALYSIS.md     # Analysis report (optional)
│   │   │   ├── figures/        # Visualizations
│   │   │   │   ├── loss.png
│   │   │   │   └── accuracy.png
│   │   │   └── ...
```

## Dependencies

Install required packages:

```bash
pip install dash dash-bootstrap-components plotly psutil
```

For GPU monitoring, ensure `nvidia-smi` is available.

## Port Allocation

- **8050**: Live Monitor (real-time training monitoring)
- **8051**: Gallery (browse all experiments)

## Design Philosophy

1. **Modular**: Components can be reused across different dashboards
2. **Centralized**: Single dashboard infrastructure for all experiments
3. **Flexible**: Works with any experiment that logs to JSONL
4. **Discoverable**: Automatic experiment discovery
5. **Linked**: Gallery links to live monitor for active experiments

## Comparison with Old Approach

**Old (Experiment-Specific)**:
```
experiments/my_experiment/code/dashboard.py  # Hard-coded for one experiment
```

**New (Modular Infrastructure)**:
```
dashboard/
├── gallery.py          # Works with ALL experiments
├── live_monitor.py     # Template for ANY experiment
└── components/         # Reusable components
```

**Benefits**:
- No code duplication
- Single place to browse all experiments
- Easy to add new experiments (just log to JSONL)
- Consistent visualization across experiments
- Easy to maintain and extend

## Future Enhancements

- [ ] Layer-by-layer visualizations (layer_viz.py)
- [ ] Real-time layer activation monitoring
- [ ] Experiment comparison view
- [ ] Metrics export (CSV, JSON)
- [ ] Alert system for training issues
- [ ] Integration with TensorBoard
- [ ] Mobile-responsive UI
- [ ] Dark mode toggle
