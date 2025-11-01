# BDH Experiment Dashboard

**Standalone web interface for viewing all experiment results, visualizations, and reports.**

---

## 🚀 Quick Start

```bash
# From anywhere in the reasoning_engine directory:
./run_dashboard.sh

# Or from the code directory:
python dashboard.py

# Custom port:
./run_dashboard.sh 8080

# Background mode:
./run_dashboard.sh 8051 --background
```

**Access:** http://localhost:8051

---

## 📊 Features

The dashboard automatically discovers and displays:

### Training Experiments
- **Training Loss History**: Charts showing loss progression over iterations
- **Layer Activation Statistics**: Per-layer activation patterns
- **Configuration**: Model architecture and training hyperparameters
- **Checkpoints**: Saved model states

### Fine-Tuning Results
- **Baseline vs Fine-Tuned Comparison**: Side-by-side accuracy charts
- **Improvement Metrics**: Percentage gains per benchmark
- **Per-Benchmark Breakdown**: Detailed results for each task

### Validation Results
- **Clean Benchmark Performance**: Results on held-out validation sets
- **Accuracy Deltas**: Pre vs post fine-tuning comparisons
- **Statistical Summaries**: Aggregated metrics

### Analysis Reports (Markdown)
- **ANALYSIS.md**: Training efficiency findings, recommendations
- **README.md**: Experiment documentation
- **Custom Reports**: Any `.md` files in experiment directories

### Visualizations (PNG)
- Training loss charts
- Activation heatmaps
- Improvement bar charts
- Custom visualizations generated during experiments

---

## 📁 How It Works

The dashboard automatically scans: `/experiments/reasoning_engine/runs/`

For each experiment directory (`runs/experiment_name/`), it looks for:
- `history.json` - Training history
- `results.json` - Fine-tuning results
- `baseline_results.json` - Pre fine-tuning baseline
- `config.json` - Model and training configuration
- `validation/validation_results.json` - Clean benchmark results
- `visualizations/*.png` - Generated charts
- `*.md` - Analysis reports and documentation

**New experiments appear automatically** - just refresh the page!

---

## 🎛️ Usage

### Starting the Dashboard

**Foreground (interactive):**
```bash
./run_dashboard.sh
# Press Ctrl+C to stop
```

**Background (keeps running):**
```bash
./run_dashboard.sh 8051 --background
# Returns PID for later stopping: kill <PID>
```

### Accessing the Dashboard

1. **Local Machine**: http://localhost:8051
2. **Over LAN**: http://192.168.0.203:8051 (replace with actual IP)
3. **SSH Tunnel**:
   ```bash
   # On local machine:
   ssh -L 8051:localhost:8051 todd@remote-server
   # Then open http://localhost:8051 locally
   ```

### Stopping the Dashboard

```bash
# If running in foreground: Ctrl+C

# If running in background:
pkill -f "dashboard.py"
# Or use the PID: kill <PID>
```

### Switching Experiments

Use the dropdown at the top of the dashboard to select different experiment runs.

---

## 🔧 Configuration

**Port:** Default 8051 (configurable via `--port`)
**Host:** Default 0.0.0.0 (all interfaces, configurable via `--host`)
**Debug:** Add `--debug` flag for development mode

---

## 📝 Adding Custom Content

### Analysis Reports
Create `ANALYSIS.md` or any `.md` file in your experiment run directory:
```
runs/your_experiment_name/ANALYSIS.md
```
The dashboard will display it in a dedicated "Analysis Reports" section.

### Visualizations
Save PNG charts to:
```
runs/your_experiment_name/visualizations/chart_name.png
```
They'll appear in the "Visualizations" section automatically.

### Custom Metrics
Add to `results.json`:
```json
{
  "improvement": { ... },
  "custom_metric": { ... }
}
```
Extend the dashboard code to display custom sections.

---

## 🆘 Troubleshooting

**Dashboard won't start:**
```bash
# Check if port is in use:
lsof -i :8051

# Kill any existing dashboard:
pkill -f "dashboard.py"
```

**No experiments showing:**
```bash
# Verify runs directory exists:
ls -lh ../runs/

# Check for valid experiment files:
ls ../runs/*/history.json
```

**Visualizations not loading:**
```bash
# Check file permissions:
ls -lh ../runs/*/visualizations/*.png

# Verify image encoding is working:
file ../runs/*/visualizations/*.png
```

---

## 🏗️ Architecture

**Files:**
- `dashboard.py`: Standalone launcher with CLI args
- `experiment_dashboard.py`: Dash app definition, data loading, chart generation
- `run_dashboard.sh`: Convenience shell launcher

**Dependencies:**
- `dash` - Web framework
- `plotly` - Interactive charts
- `dash-bootstrap-components` - UI components

**Data Flow:**
```
runs/ directories
    ↓
find_experiment_runs()
    ↓
load JSON, MD, PNG files
    ↓
create_experiment_card()
    ↓
Dash callback updates view
    ↓
Browser renders HTML/JS
```

---

## 🎯 Best Practices

1. **Keep it running**: Launch in background mode so you can always check results
2. **Document experiments**: Add ANALYSIS.md for significant findings
3. **Use consistent naming**: `experiment_YYYYMMDD_HHMMSS` for chronological sorting
4. **Generate visualizations**: Charts make patterns obvious at a glance
5. **Version results**: Git-track markdown reports but ignore large binaries

---

## 📚 Related Documentation

- Training: `code/train_balanced.py`
- Fine-Tuning: `code/finetune_reward.py`
- Validation: `code/validate_models.py`
- Visualizations: `code/generate_training_analysis_viz.py`

---

**Status:** ✅ Production Ready
**Last Updated:** November 1, 2025
