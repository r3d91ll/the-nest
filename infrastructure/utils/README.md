# BDH Utilities

Centralized utilities for the BDH (Baby Dragon Hatchling) project.

## Overview

This package contains reusable utilities that can be imported by experiments, training scripts, and other parts of the BDH application.

## Location

```
/home/todd/olympus/models/BDH/src/utils/
```

## Contents

### dashboard/

Live monitoring dashboards for experiments:

**Components:**
- `live_monitor.py` - Real-time monitoring for individual experiments
- `gallery.py` - Multi-experiment gallery view
- `components/experiment_config.py` - Dynamic configuration loader
- `components/live_metrics.py` - Training metrics charts
- `components/live_viz_3d.py` - 3D model visualizations

**Usage:**
```bash
cd /home/todd/olympus/models/BDH
python -m src.utils.dashboard.live_monitor --experiment phase1_text_enrichment/runs/liberal_education --port 8050
python -m src.utils.dashboard.gallery --port 8051
```

**Features:**
- Auto-detects model architecture from config.json
- Dynamic layer visualization (adapts to any layer count)
- Real-time metrics (loss, GPU, cross-modal alignment)
- 3D architecture visualization

See `dashboard/INTEGRATION_GUIDE.md` for detailed setup instructions.

### experiment_utils.py

Core experiment utilities for training scripts:

**Clean-Start Pattern:**
- `add_clean_start_argument()` - Add --clean-start flag to argparse
- `clean_experiment_artifacts()` - Remove checkpoints, metrics, configs
- `check_existing_checkpoints()` - Warn about existing checkpoints
- `handle_clean_start()` - Main convenience function

**README Generation:**
- `generate_experiment_readme()` - Auto-generate comprehensive README.md
- `update_readme_section()` - Update specific sections during training
- `_calculate_model_params()` - Auto-calculate transformer parameters
- `_format_param_count()` - Human-readable format (e.g., "403.2M")
- `_format_curriculum()` - Format curriculum as markdown

### report_generator.py

PDF report generation for experiment status reports:

**Features:**
- Comprehensive PDF reports with experiment details, dataset composition, training metrics, and checkpoint inventory
- Automatic chart generation (training curves, dataset pie charts)
- Markdown README parsing and formatting
- Shareable reports for colleagues (typically 200-500KB)

**Usage:**
```bash
# Quick usage with convenience script
./generate_report.sh BDH_v12_Unified_Dataset

# Direct Python usage
python -m src.utils.report_generator --run experiments/BDH_v12_Unified_Dataset/runs/20251118_162424
```

See `REPORT_GENERATOR_GUIDE.md` for detailed documentation.

### Example Files

- `EXAMPLE_clean_start_usage.py` - Examples for clean-start utilities
- `EXAMPLE_readme_generation.py` - Examples for README auto-generation

## Usage

### From Experiment Scripts

```python
# Import from centralized location
from src.utils import (
    add_clean_start_argument,
    handle_clean_start,
    generate_experiment_readme
)

# Setup argparse
parser = argparse.ArgumentParser()
add_clean_start_argument(parser)
args = parser.parse_args()

# Handle clean-start
OUTPUT_DIR = Path("runs/my_experiment")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
handle_clean_start(OUTPUT_DIR, args.clean_start)

# Generate README
generate_experiment_readme(
    output_dir=OUTPUT_DIR,
    config=config,
    experiment_name="My Experiment",
    hypothesis="Testing hypothesis..."
)
```

### From Other Modules

The utilities can be imported from any Python script in the BDH project:

```python
from src.utils import generate_experiment_readme, clean_experiment_artifacts
```

## Benefits

1. **Code Reusability**: No duplication across experiments
2. **Consistency**: Same patterns everywhere
3. **Maintainability**: Single source of truth for common operations
4. **Documentation**: Auto-generated READMEs ensure consistent documentation

## Adding New Utilities

To add new shared utilities:

1. Add your function to `experiment_utils.py` (or create a new module)
2. Add imports to `__init__.py`
3. Update `__all__` export list
4. Create example usage file if complex
5. Update this README

## Migration from Local Copies

If you have local copies of these utilities in experiment directories:

1. Remove local copies
2. Update imports to use `from src.utils import ...`
3. Verify functionality with your experiment

## See Also

- `EXAMPLE_clean_start_usage.py` - Detailed clean-start examples
- `EXAMPLE_readme_generation.py` - Detailed README generation examples
