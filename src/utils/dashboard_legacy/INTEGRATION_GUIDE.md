# Live Monitor Integration Guide

**Updated**: 2025-11-02

This guide explains how to integrate the live monitoring dashboard into any BDH experiment.

## Overview

The live monitor now **automatically detects** model architecture and experiment configuration from your experiment's `config.json` file. No hardcoded values!

## Quick Start

### 1. Ensure Your Experiment Has config.json

The monitor requires a `config.json` file in your experiment run directory with the following structure:

```json
{
  "experiment": "your_experiment_name",
  "version": "1.0",
  "hypothesis": "Your hypothesis here",
  "batch_size": 1,
  "block_size": 256,
  "learning_rate": 0.001,
  "max_iters": 100000,
  "model": {
    "n_embd": 1024,
    "n_layer": 16,
    "n_head": 16,
    "vocab_size": 256
  },
  "curriculum": {
    "0": {
      "name": "Level 0: Foundations",
      ...
    },
    ...
  }
}
```

**Required fields in `model` section**:
- `n_layer`: Number of transformer layers
- `n_embd`: Embedding dimension
- `n_head`: Number of attention heads
- `vocab_size`: Vocabulary size

**Optional**:
- `curriculum`: Dictionary of curriculum levels (for level progression charts)
- `block_size`: Context window size (defaults to 512)

### 2. Launch the Monitor

```bash
cd /home/todd/olympus/models/BDH

# Monitor specific experiment
python -m src.utils.dashboard.live_monitor --experiment phase1_text_enrichment/runs/liberal_education --port 8050

# Auto-discover latest experiment
python -m src.utils.dashboard.live_monitor --auto --port 8050

# Custom host and debug mode
python -m src.utils.dashboard.live_monitor --experiment my_experiment --host 0.0.0.0 --port 8050 --debug

# Or use the direct script (from BDH root)
python src/utils/dashboard/live_monitor.py --experiment phase1_text_enrichment/runs/liberal_education --port 8050
```

### 3. Access the Dashboard

Open your browser to: `http://localhost:8050`

The dashboard will show:
- **Correct model architecture** (e.g., "16 Layers × 1024D Embedding × 16 Heads")
- **All layers in visualizations** (sliders adapt to actual layer count)
- **Experiment metadata** from config.json
- **Curriculum level names** (if provided)

## What Changed?

### Before (Hardcoded)

```python
# ❌ Old: Hardcoded configuration
MODEL_CONFIG = {
    'n_layer': 6,    # WRONG for 16-layer models!
    'n_embd': 256,   # WRONG for 1024D models!
    'n_head': 4,     # WRONG for 16-head models!
    ...
}
```

**Problems**:
- Dashboard showed "6 Layers, 256D" for ALL experiments
- Slider limited to L0-L5 (couldn't access L6-L15)
- 3D visualization showed wrong architecture
- Required manual editing for each experiment

### After (Dynamic)

```python
# ✅ New: Loaded from experiment's config.json
exp_config = load_experiment_config(experiment_dir)
model_config = exp_config.model_config  # Automatically reads n_layer, n_embd, etc.
viz_3d = BDH3DVisualizer(checkpoint_path, model_config=model_config)
```

**Benefits**:
- Dashboard auto-detects correct architecture
- Sliders adapt to actual layer count (L0-L15 for 16-layer models)
- 3D visualization shows correct structure
- Works for ANY model configuration
- No manual editing required

## Integration Checklist

When creating a new experiment:

- [ ] **Create config.json** with model architecture
- [ ] **Include curriculum section** (if using curriculum training)
- [ ] **Save config.json** to run directory before training starts
- [ ] **Launch dashboard** with `--experiment` flag
- [ ] **Verify** correct architecture shown in dashboard

## Example: Phase 2 Grokking Study

```bash
# 1. Experiment saves config.json at start
experiments/phase2_grokking_study/runs/grokking_20251102/config.json

# 2. Launch dashboard
python live_monitor.py --experiment phase2_grokking_study/runs/grokking_20251102 --port 8051

# 3. Dashboard auto-detects:
#    - 16 layers × 1024D embedding × 16 heads (403M params)
#    - Curriculum levels with custom names
#    - Experiment: "grokking_induced_generalization"
```

## Troubleshooting

### Dashboard Shows Default 6-Layer Configuration

**Problem**: config.json not found or malformed

**Solution**:
1. Check that `config.json` exists in experiment run directory
2. Validate JSON syntax (use `python -m json.tool config.json`)
3. Ensure `model` section has required fields

**Example fix**:
```bash
cd experiments/my_experiment/runs/my_run
cat config.json  # Verify exists and is valid JSON
python -m json.tool config.json  # Check syntax
```

### Import Errors When Running Dashboard

**Problem**: Module not found errors after moving to src/utils/

**Solution**:
Run from BDH repository root:
```bash
cd /home/todd/olympus/models/BDH
python -m src.utils.dashboard.live_monitor --experiment ...
```

Or set PYTHONPATH if running directly:
```bash
export PYTHONPATH=/home/todd/olympus/models/BDH:$PYTHONPATH
python src/utils/dashboard/live_monitor.py --experiment ...
```

### Slider Only Shows 6 Layers But Model Has 16

**Problem**: Old browser cache or config not loaded

**Solution**:
1. Hard refresh browser (Ctrl+Shift+R)
2. Restart dashboard with `--debug` to see config loading
3. Check console output for config errors

### Architecture Display Shows Wrong Dimensions

**Problem**: config.json has incorrect values

**Solution**:
1. Verify config.json matches actual model initialization
2. Check training script creates config correctly
3. Ensure model architecture saved at training start

## Advanced: Custom Configuration Loader

If your experiment uses a non-standard config format, you can extend the loader:

```python
from src.utils.dashboard.components.experiment_config import ExperimentConfig

class MyCustomConfig(ExperimentConfig):
    def _extract_model_config(self):
        # Custom parsing logic
        return {
            'n_layer': self.raw_config['my_custom_field']['layers'],
            'n_embd': self.raw_config['my_custom_field']['dims'],
            ...
        }

# Use in main()
exp_config = MyCustomConfig(experiment_dir)
```

## Files Modified

This integration involved the following changes:

1. **New**: `src/utils/dashboard/components/experiment_config.py`
   - Configuration loader with fallback defaults
   - Automatic architecture detection
   - Curriculum level name extraction

2. **Updated**: `src/utils/dashboard/components/live_viz_3d.py`
   - Removed hardcoded `MODEL_CONFIG`
   - Accepts `model_config` parameter in `__init__`
   - Dynamic architecture visualization

3. **Updated**: `src/utils/dashboard/live_monitor.py`
   - Loads experiment config in `main()`
   - Passes config to visualizer
   - Dynamic slider generation based on actual layer count
   - Updated all callbacks to use dynamic config

4. **Relocated**: `dashboard/` → `src/utils/dashboard/`
   - Better organization: all code under src/
   - Dashboard is a utility, belongs with other utilities
   - Run via: `python -m src.utils.dashboard.live_monitor`

## Benefits Summary

✅ **No more hardcoded values** - All config from experiment
✅ **Works with any model size** - 6 layers, 16 layers, 32 layers, etc.
✅ **Accurate visualizations** - 3D architecture matches reality
✅ **Easy integration** - Just save config.json and launch
✅ **Backward compatible** - Falls back to defaults if config missing
✅ **Future-proof** - New experiments work automatically

---

**Questions?** See `src/utils/dashboard/components/experiment_config.py` for implementation details.
