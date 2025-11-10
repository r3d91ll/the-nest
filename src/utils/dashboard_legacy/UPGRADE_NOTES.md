# BDH Dashboard Upgrade - Multi-Experiment Support

## What Changed

The BDH Live Monitor has been redesigned from a single-experiment viewer to a multi-experiment dashboard with auto-discovery.

## Key Features

### 1. Auto-Discovery
- Scans `/home/todd/olympus/models/BDH/experiments/` for all directories with README.md
- Discovers both top-level experiments and runs subdirectories
- Shows 📊 for experiments with metrics, 📝 for README-only

### 2. Experiment Selector
- **Dropdown at top of dashboard** to select which experiment to view
- No need to restart dashboard to switch experiments
- Clean display names extracted from README first line

### 3. Graceful Degradation
- **README tab is always available** (even without metrics)
- Metrics tab shows "No Training Data Yet" message when metrics.jsonl doesn't exist
- Metrics summary hidden when no training data
- All visualizations work when checkpoints available

### 4. Simplified Usage

**OLD:**
```bash
# Required --experiment argument
python live_monitor.py --experiment phase1_text_enrichment/liberal_education_20251101_223206

# Must restart to view different experiment
```

**NEW:**
```bash
# Just launch once - no experiment argument needed
python live_monitor.py

# Optionally specify port
python live_monitor.py --port 8050
```

## Implementation Details

### New Functions
- `discover_experiments()` - Scans experiments directory for README.md files
- `load_readme()` - Loads README content for selected experiment
- `get_experiment_metrics()` - Returns (metrics_monitor, viz_3d) tuple or None

### UI Changes
- Added `dcc.Store` component to track selected experiment
- Added experiment dropdown selector (prominent at top)
- README moved to first tab (always accessible)
- Metrics tab content dynamically rendered based on availability
- All other tabs remain the same

### Callback Changes
- All callbacks now receive `selected-experiment` from dcc.Store
- Metrics callbacks return empty figures if no data
- Tab content callbacks render different layouts based on data availability

## Migration Guide

1. **Backup created**: Original file saved as `live_monitor_single_experiment.py.backup`

2. **No command-line changes needed**: Just run `python live_monitor.py`

3. **All existing visualizations preserved**: 3D architecture, metrics, activations, attention, neurons

4. **Experiment structure unchanged**: Still expects same directory structure with metrics.jsonl and checkpoints

## Discovered Experiments

On startup, dashboard discovers:
- Top-level experiment directories with README.md
- Subdirectories in `runs/` folders with README.md
- Displays count of experiments with/without training data

## Example Startup Output

```
================================================================================
BDH LIVE TRAINING MONITOR - MULTI-EXPERIMENT DASHBOARD
================================================================================
🌐 Dashboard URL: http://localhost:8050

📁 Discovered 11 experiments:
   📊 Liberal Education Curriculum: A Developmental Training Dataset
   📝 Phase 2: Grokking Study - Liberal Education Curriculum
   📝 Shakespeare Baseline Training
   ... and 8 more

📊 1 with training data
📝 10 with README only

📑 Features:
   - Dropdown selector to switch between experiments
   - README display for ALL experiments
   - Training metrics (when available)
   - 3D architecture visualization
   - Live activations, attention flow, neuron details
================================================================================
```

## Testing

To verify the upgrade:

1. Launch dashboard: `python live_monitor.py`
2. Open http://localhost:8050
3. Check experiment dropdown at top
4. Select experiment with metrics - should see full dashboard
5. Select experiment without metrics - should see README + "No Training Data Yet"
6. All tabs should work without errors

## Rollback

If needed, restore original:
```bash
cp live_monitor_single_experiment.py.backup live_monitor.py
```
