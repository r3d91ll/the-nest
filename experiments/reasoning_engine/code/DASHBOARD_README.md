# Experiment Results Dashboard

A simple Dash-based web dashboard for viewing all BDH experiment results, visualizations, and metrics.

## Features

- **Browse all experiment runs** via dropdown selector
- **Training history** charts showing loss progression
- **Fine-tuning results** with baseline vs fine-tuned comparisons
- **Validation results** on clean benchmarks (when available)
- **Embedded visualizations** - all PNG charts displayed inline
- **Summary statistics tables** with improvement percentages
- **File location references** for raw JSON data

## Quick Start

```bash
# From the code directory
cd /home/todd/olympus/models/BDH/experiments/reasoning_engine/code

# Activate venv
source ../../../venv/bin/activate

# Launch dashboard (default port 8051)
python experiment_dashboard.py

# Open browser to:
# http://localhost:8051
```

## Usage

```bash
# Custom port
python experiment_dashboard.py --port 8080

# Debug mode
python experiment_dashboard.py --debug

# Custom host (allow external access)
python experiment_dashboard.py --host 0.0.0.0 --port 8051
```

## What's Displayed

For each experiment run, the dashboard shows:

### 1. Configuration
- Model hyperparameters
- Training settings
- Benchmark datasets used

### 2. Training History (if available)
- Interactive loss progression chart
- Layer activation patterns over time

### 3. Fine-Tuning Results (if available)
- Summary statistics table
- Baseline vs fine-tuned accuracy comparison
- Improvement percentages per benchmark
- Average improvement across all benchmarks

### 4. Validation Results (if available)
- Clean benchmark performance
- Generalization testing on unseen data
- Layer dominance changes

### 5. Visualizations
- All PNG charts from `runs/{experiment}/visualizations/`
- Base64-encoded and embedded inline
- Includes:
  - Summary statistics
  - Improvement percentages
  - Baseline vs fine-tuned comparisons
  - Accuracy matrices
  - Absolute improvement charts
  - Layer dominance changes

### 6. Raw Data
- File paths to JSON data files
- Easy access to raw results for further analysis

## Experiment Types Detected

- **Multi-Domain Training** (`balanced_*`): Initial training on 8 diverse benchmarks
- **Reward-Modulated Fine-Tuning** (`finetune_*`): Post-training refinement with reward scaling

## Data Structure

The dashboard expects this directory structure:

```
runs/
├── balanced_YYYYMMDD_HHMMSS/
│   ├── config.json              # Training configuration
│   ├── history.json             # Training loss history
│   └── checkpoint_iter_*.pt     # Model checkpoints
│
└── finetune_YYYYMMDD_HHMMSS/
    ├── config.json              # Fine-tuning configuration
    ├── results.json             # Fine-tuning results
    ├── baseline_results.json    # Pre-fine-tuning baseline
    ├── visualizations/          # PNG charts
    │   ├── summary_statistics.png
    │   ├── improvement_percentages.png
    │   ├── baseline_vs_finetuned.png
    │   ├── accuracy_matrix.png
    │   ├── absolute_improvement.png
    │   └── layer_dominance_changes.png
    └── validation/              # Validation results (if run)
        └── validation_results.json
```

## Technical Details

- **Framework**: Dash + Plotly + Bootstrap
- **Image Handling**: Base64 encoding (no assets folder required)
- **Port**: 8051 (default) - different from live viz on 8050
- **Host**: 0.0.0.0 (accessible from network)
- **Auto-refresh**: No (static dashboard, reload page for updates)

## Notes

- Dashboard runs independently of training/validation
- Images are embedded as base64 (larger initial load, no external deps)
- Dropdown shows all runs in `runs/` directory (sorted by date, newest first)
- If validation is still running, results won't appear until complete
- Compatible with existing experiment structure (no changes needed)

## Comparison to Live Visualization

| Feature | Experiment Dashboard | Live Viz (`validate_with_viz.py`) |
|---------|---------------------|-----------------------------------|
| Port | 8051 | 8050 |
| Purpose | Browse all past results | Real-time validation monitoring |
| Updates | Static (reload to update) | Live (every 2 seconds) |
| Data | All experiments | Current validation only |
| GPU | None (visualization only) | GPU 2 (model inference) |
| Charts | Plotly (result summaries) | 3D neuron activations |

## Example Session

```bash
$ python experiment_dashboard.py

======================================================================
BDH EXPERIMENT DASHBOARD
======================================================================

✓ Found 12 experiment runs
  - finetune_20251101_111453
  - balanced_20251101_084732
  - balanced_20251101_084249
  ...

🌐 Starting dashboard on http://localhost:8051
📊 Visualizations, metrics, and results ready to view

Press Ctrl+C to stop the dashboard

Dash is running on http://0.0.0.0:8051/
```

Then open browser to `http://localhost:8051` and use dropdown to select experiments.

## Troubleshooting

### Dashboard won't start
- Check if port 8051 is already in use: `sudo netstat -luntp | grep 8051`
- Try different port: `python experiment_dashboard.py --port 8080`

### No experiments showing
- Verify runs directory exists: `ls -la ../runs/`
- Check for JSON files: `find ../runs -name "*.json"`

### Images not loading
- Check PNG files exist: `ls ../runs/finetune_*/visualizations/`
- Base64 encoding errors will show in terminal

### Performance issues
- Large experiments with many visualizations may load slowly
- Base64 encoding increases initial page load time
- Consider using fewer/smaller images if needed
