# BDH (Baby Dragon Hatchling) Codebase Analysis

**Repository**: `/home/todd/olympus/models/BDH/`  
**Primary Focus**: Studying layer specialization and task complexity in post-transformer architectures  
**Status**: Active research with 14 experiments investigating layer-specific feature emergence

---

## Directory Structure Overview

```
BDH/
├── bdh.py                         # Core model architecture (6-layer post-transformer)
├── train.py                       # Basic training script (Shakespeare baseline)
├── src/                           # Reusable source code
│   ├── models/
│   │   ├── bdh_instrumented.py   # BDH with hooks for internal state capture
│   │   └── hebbian_memory_prototype.py  # Alternative memory mechanisms
│   ├── data_prep/                # Dataset preparation utilities
│   │   ├── prepare_arc_dataset.py
│   │   ├── prepare_gsm8k_dataset.py
│   │   ├── prepare_math_dataset.py
│   │   ├── generate_arithmetic_simple.py
│   │   └── generate_math_undergrad.py
│   ├── analysis/                 # Analysis tools
│   │   └── analyze_conveyance.py
│   ├── training/                 # Training utilities
│   └── utils/                    # Reusable utilities
│       ├── experiment_utils.py   # Clean-start, README generation
│       └── dashboard/            # Centralized experiment monitoring
│           ├── live_monitor.py   # Port 8050 - real-time training monitor
│           ├── gallery.py        # Port 8051 - browse all experiments
│           └── components/       # Reusable dashboard components
├── experiments/                  # 14 major experiments
│   ├── shakespeare_baseline/     # Baseline text task
│   ├── arc_training/            # Abstract reasoning corpus
│   ├── gsm8k_training/          # Mathematical word problems
│   ├── math_undergrad/          # Undergraduate competition math
│   ├── arithmetic_simple/       # Pure arithmetic primitives
│   ├── phase1_text_enrichment/  # Liberal education curriculum (6 levels)
│   ├── phase2_grokking_study/   # Grokking through curriculum cycling
│   ├── reasoning_engine/        # Cross-modal reasoning development
│   ├── math_competition/        # Competition-level mathematics
│   ├── layer1_patterns/         # Layer-specific feature analysis
│   ├── neuron_1763_analysis/    # Individual neuron tracking
│   ├── hebbian_patterns_analysis/
│   ├── bayesian_surprise_correlation/
│   └── unified_analysis/        # Cross-dataset analysis
├── training-datasets/           # Data (gitignored, not in repo)
│   ├── arc/
│   ├── gsm8k/
│   ├── MATH/
│   └── math-primitives/
├── tests/                       # Unit tests
├── scripts/                     # Utility scripts
├── venv/                        # Python environment
└── docs/                        # Documentation (hypothesis, results, logs)
```

---

## Core Model Architecture

### BDH (Baby Dragon Hatchling)

**Base Class**: `bdh.BDH` (from `bdh.py`)  
**Configuration**: `BDHConfig` dataclass

**Architecture Parameters** (fixed across all experiments):
```python
n_layer: int = 6                          # 6 transformer layers
n_embd: int = 256                         # Embedding dimension (D)
n_head: int = 4                           # Attention heads
mlp_internal_dim_multiplier: int = 128    # MLP multiplier
vocab_size: int = 256                     # Byte-level encoding

# Derived sizes:
# N (neurons per head) = D × 128 / nh = 256 × 128 / 4 = 8,192
# Total neurons per layer = nh × N = 4 × 8,192 = 32,768
# Total parameters ≈ 25.3M
```

**Key Components**:
- **Attention with RoPE**: Rotary position embeddings (custom `Attention` class)
- **Hebbian Learning**: Synapse strengthening via element-wise product: `xy_sparse = x_sparse * y_sparse`
- **Sparse Activation**: ReLU-gated sparse representations per layer
- **Byte-Level Encoding**: 256 vocabulary (0-255 for bytes)

**Forward Pass** (simplified):
```
1. Embed tokens → x: (B, 1, T, D)
2. For each layer:
   - Sparse encoding: x_latent = x @ encoder → x_sparse = ReLU(x_latent)
   - Attention: yKV = attn(x_sparse, x_sparse, x)
   - Hebbian product: xy_sparse = x_sparse * y_sparse
   - MLP + residual: x = ln(x + decoder(xy_sparse))
3. Logits: x @ lm_head
```

### InstrumentedBDH

**File**: `src/models/bdh_instrumented.py`

Extends `BDH` to capture internal states for analysis:
- `x_sparse`: Activation sparsity per layer
- `xy_sparse`: Hebbian products
- `embeddings`: Token embeddings
- `synapse_matrices`: Weight matrices (encoder, decoder, lm_head)

**Methods**:
- `enable_capture()` / `disable_capture()`: Toggle state capture
- `get_sparsity_stats()`: Compute sparsity metrics
- `get_synapse_matrices()`: Extract learned weights

---

## Key Architecture Patterns

### 1. Model Variants

**Base Model** (`bdh.py`):
- Production model: 6 layers, 256 embedding, 4 heads
- Used for training on all datasets
- No instrumentation overhead

**Instrumented Model** (`bdh_instrumented.py`):
- Same architecture as base
- Captures internal states during inference
- Used for layer analysis and visualization
- Adds minimal overhead (CPU detach operations)

### 2. Training Scripts Pattern

Each experiment has its own training code in `experiments/{exp_name}/code/`:
- Dataset-specific data loading
- Custom training loops with curriculum, scheduling, or custom metrics
- Logging to JSONL format for dashboard monitoring
- README generation describing experimental setup

**Typical Structure**:
```python
from src.utils import add_clean_start_argument, handle_clean_start
from src.models import InstrumentedBDH or BDH
from bdh import BDHConfig

# 1. Setup
parser = add_clean_start_argument(argparse.ArgumentParser())
args = parser.parse_args()
OUTPUT_DIR = Path("runs/experiment_name")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
handle_clean_start(OUTPUT_DIR, args.clean_start)

# 2. Model and training
config = BDHConfig()
model = BDH(config).to(device)

# 3. Training loop with metrics logging
for iteration in range(max_iters):
    loss = train_step()
    log_metrics({
        'iteration': iteration,
        'loss': loss.item(),
        'gpu_mem': get_gpu_memory(),
        'custom_metric': value
    })
```

### 3. Data Preparation Pattern

Files in `src/data_prep/`:
- **prepare_*.py**: Load datasets, serialize to text format, save to `training-datasets/`
- **generate_*.py**: Synthetic dataset generation (arithmetic, math undergrad)

**Output Format**: JSONL or plain text, byte-encoded (vocab size 256)

**Example: ARC Dataset**
```python
# Input: ARC JSON tasks
# Output: Serialized text format
# ├── training-datasets/arc/train.txt
# ├── training-datasets/arc/val.txt
# └── training-datasets/arc/task_boundaries.json (for analysis)
```

---

## Utilities Package (`src/utils/`)

### experiment_utils.py

**Clean-Start Pattern** (reusable 2-liner):
```python
parser = add_clean_start_argument(parser)
handle_clean_start(OUTPUT_DIR, args.clean_start)
```

Functions:
- `add_clean_start_argument()`: Add --clean-start flag to parser
- `handle_clean_start()`: Clean old artifacts or warn about existing checkpoints
- `clean_experiment_artifacts()`: Remove checkpoints, metrics, figures
- `check_existing_checkpoints()`: List existing checkpoints

**README Generation** (auto-documents experiments):
```python
generate_experiment_readme(
    output_dir=Path("runs/my_experiment"),
    config={
        'model': {'num_layers': 6, 'embedding_dim': 256, ...},
        'training': {'batch_size': 1, 'learning_rate': 0.001, ...}
    },
    experiment_name="My Experiment",
    hypothesis="Test if X leads to Y...",
    architecture_notes="Optional details",
    data_sources="Dataset descriptions"
)
```

Output: Automatically generated `README.md` with:
- Model specifications
- Training configuration
- Hypothesis
- Monitoring instructions

### Dashboard Infrastructure (`src/utils/dashboard/`)

**Two-Dashboard System**:

**1. Live Monitor (Port 8050)**
- Real-time training monitoring template
- Reads metrics from `runs/{experiment}/metrics.jsonl`
- Features:
  - Loss curves
  - GPU/CPU/RAM usage
  - Curriculum level progression
  - Cross-modal alignment tracking
  - Layer-by-layer visualizations
  - README display

Usage:
```bash
cd src/utils/dashboard
python live_monitor.py --experiment experiments/my_exp/runs/run_123
# or auto-discover latest:
python live_monitor.py --auto
```

**2. Gallery Dashboard (Port 8051)**
- Browse ALL experiments across BDH project
- Automatic experiment discovery
- Features:
  - Experiment cards with README
  - Results display
  - Figure viewing
  - Links to live monitor

Usage:
```bash
python gallery.py --port 8051
```

**Reusable Components** (`components/`):
- `live_metrics.py`: Metrics reading and chart creation
- `experiment_card.py`: Experiment display cards
- `experiment_config.py`: Config file handling
- `layer_viz.py`: Layer visualization utilities
- `live_viz_3d.py`: 3D model visualization

**Metrics Format** (JSONL):
```json
{"timestamp": 1.0, "iteration": 0, "loss": 5.58, "current_level": 0, 
 "gpu_util": 100, "gpu_mem_used": 22518, "cpu_percent": 4.3, "ram_percent": 31.4}
```

---

## Experiments Organization

### Experiment Structure Pattern

Each experiment follows this pattern:

```
experiments/{experiment_name}/
├── README.md                    # Experiment design and hypothesis
├── SETUP_STATUS.md             # (optional) Implementation checklist
├── code/                       # Training/analysis scripts
├── data/                       # Dataset preparation/storage
├── runs/                       # Experiment runs (timestamped)
│   └── {timestamp}/
│       ├── README.md           # Auto-generated run documentation
│       ├── config.json         # Experiment configuration
│       ├── metrics.jsonl       # Training metrics (real-time)
│       ├── checkpoint_*.pt     # Model checkpoints
│       └── figures/            # Visualizations
└── models/ or results/         # (Optional) Saved models/analysis
```

### Current Experiments (14 Total)

**1. Baseline Tasks**:
- **shakespeare_baseline**: Small text dataset baseline
- **arithmetic_simple**: Pure arithmetic expressions (synthetic)
- **math_undergrad**: University-level math problems

**2. Complex Reasoning**:
- **arc_training**: Abstract reasoning corpus (visual logic puzzles)
- **gsm8k_training**: Mathematical word problems
- **math_competition**: MATH dataset (competition math)

**3. Progressive Curriculum**:
- **phase1_text_enrichment**: Liberal education curriculum
  - 6 levels: Preschool → College
  - 4 modalities: Text, Visual (ARC), Audio (LibriSpeech), Commands (bash)
  - Goal: Test if broad foundational training creates richer representations
  
- **phase2_grokking_study**: Grokking through curriculum cycling
  - Trains to 95% convergence on each level
  - Cycles through all levels repeatedly (max 50 cycles)
  - Auto-stops when grokking detected (5 criteria)
  - Explores if overtraining induces phase transitions

**4. Analysis & Validation**:
- **reasoning_engine**: Cross-modal reasoning development
- **layer1_patterns**: Decode patterns in layer 1
- **neuron_1763_analysis**: Track individual neuron behavior
- **hebbian_patterns_analysis**: Hebbian synapse patterns
- **bayesian_surprise_correlation**: Surprise metrics correlation
- **unified_analysis**: Cross-dataset comparison

### Key Finding: Layer Specialization

Critical discovery from three-dataset comparison:

| Dataset | Strongest Layer | Max Activation | Task Type |
|---------|-----------------|----------------|-----------|
| GSM8K | Layer 0 | 89.3 | Math word problems |
| Shakespeare | Layer 1 | 90.0 | Natural language |
| ARC | Layer 5 | 120.1 | Abstract reasoning |

**Insight**: Layer activation does NOT follow simple complexity→depth mapping. Layer 0 dominance in math suggests it represents foundational primitives, not "simple" processing.

---

## Common Workflows

### Setting Up Environment

```bash
cd /home/todd/olympus/models/BDH

# Create virtual environment (if needed)
python -m venv venv
source venv/bin/activate

# Install dependencies (from requirements.txt)
pip install torch numpy requests
# For dashboard: pip install dash dash-bootstrap-components plotly psutil

# Set PYTHONPATH
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
```

### Running an Experiment

```bash
# 1. Prepare dataset
python src/data_prep/prepare_arc_dataset.py

# 2. Run training with clean start
cd experiments/my_experiment/code
python train.py --clean-start

# 3. Monitor with live dashboard (separate terminal)
cd src/utils/dashboard
python live_monitor.py --auto
# Visit: http://localhost:8050

# 4. Browse all experiments
python gallery.py
# Visit: http://localhost:8051
```

### Creating a New Experiment (Mandatory Workflow)

**IMPORTANT**: Follow this exact pattern from CLAUDE.md:

```
1. Design Complete       → Document hypothesis, methodology
2. README.md Written    → Comprehensive design review
3. Folder Structure     → Create code/, data/, runs/
4. Dashboard Ready     → Verify metrics.jsonl integration
5. User Review        → Get explicit approval
6. Code Implementation → ONLY THEN write training scripts
```

**Checklist Before Coding**:
- [ ] Experiment folder created: `experiments/experiment_name/`
- [ ] README.md written with research question, hypothesis, methodology
- [ ] Folder structure: code/, data/, runs/
- [ ] Dashboard integration verified (any JSONL metrics auto-discovered)
- [ ] User has reviewed and approved design

### Adding a New Training Script

```python
#!/usr/bin/env python3
"""Train BDH on my dataset."""

import argparse
from pathlib import Path
import json
import time
from src.utils import add_clean_start_argument, handle_clean_start, generate_experiment_readme
from bdh import BDH, BDHConfig

OUTPUT_DIR = Path("runs/my_experiment")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Clean start handling
parser = add_clean_start_argument(argparse.ArgumentParser())
args = parser.parse_args()
handle_clean_start(OUTPUT_DIR, args.clean_start)

# 2. Model setup
config = BDHConfig()
model = BDH(config).to(device)

# 3. Auto-generate README
config_dict = {
    'experiment_id': 'my_experiment',
    'model': {
        'num_layers': 6,
        'embedding_dim': 256,
        'num_heads': 4,
        'vocab_size': 256,
    },
    'training': {
        'batch_size': 1,
        'learning_rate': 0.001,
        'max_iterations': 100000,
        'device': str(device)
    }
}

generate_experiment_readme(
    output_dir=OUTPUT_DIR,
    config=config_dict,
    experiment_name="My Experiment",
    hypothesis="Testing whether X improves Y..."
)

# 4. Training loop with metrics logging
metrics_file = OUTPUT_DIR / "metrics.jsonl"

for iteration in range(max_iters):
    loss = train_step()
    
    # Log metrics (dashboard reads this)
    with open(metrics_file, 'a') as f:
        json.dump({
            'timestamp': time.time(),
            'iteration': iteration,
            'loss': float(loss.item()),
            'gpu_mem': get_gpu_memory(),
        }, f)
        f.write('\n')
    
    if iteration % 100 == 0:
        print(f"Iteration {iteration}: loss={loss:.4f}")
```

### Analysis Workflow

```python
# Use InstrumentedBDH for analysis
from src.models import InstrumentedBDH

model = InstrumentedBDH(config)
model.load_state_dict(torch.load("checkpoint.pt"))
model.enable_capture()

# Run inference
with torch.no_grad():
    logits, loss = model(batch)

# Extract internal states
sparsity_stats = model.get_sparsity_stats()
synapse_matrices = model.get_synapse_matrices()
```

---

## Key Files Reference

**Core Model**:
- `/home/todd/olympus/models/BDH/bdh.py` (500 lines) - BDH architecture

**Training Infrastructure**:
- `/home/todd/olympus/models/BDH/train.py` - Basic training template
- `src/utils/experiment_utils.py` - Reusable experiment utilities

**Data Preparation**:
- `src/data_prep/prepare_*.py` - Dataset loaders
- `src/data_prep/generate_*.py` - Synthetic data generators

**Analysis**:
- `src/models/bdh_instrumented.py` - Instrumented version for analysis
- `src/analysis/analyze_conveyance.py` - Conveyance framework analysis

**Dashboard**:
- `src/utils/dashboard/live_monitor.py` - Real-time training monitor (Port 8050)
- `src/utils/dashboard/gallery.py` - Experiment gallery (Port 8051)
- `src/utils/dashboard/components/live_metrics.py` - Metrics reading/charting

---

## Important Notes

### Git Ignore Policy

**Large files excluded**:
- `training-datasets/` - Training data (download separately)
- `experiments/*/models/` and `experiments/*/results/` - Large checkpoints
- `*.pt`, `*.pth`, `*.ckpt` - Model files
- `*.log` - Training logs
- `__pycache__/`, `venv/`

**Always committed**:
- `experiments/*/code/` - Training scripts
- `experiments/*/README.md` - Experiment documentation
- `src/` - Source code

### Known Issues

**Critical Bug** (FIXED in analysis):
- `experiments/math_competition/code/analyze_math_layers_optimized.py` was analyzing 4 attention heads instead of 32,768 neurons
- See `ARCHITECTURE_VERIFICATION_REPORT.md` for details
- Affects validity of MATH competition experiment conclusions

### Dependencies

**requirements.txt** (minimal):
```
torch
numpy
requests
```

**For dashboard**:
```
dash
dash-bootstrap-components
plotly
psutil
```

---

## Quick Reference Commands

```bash
# Navigate to BDH
cd /home/todd/olympus/models/BDH

# Setup
source venv/bin/activate
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

# Test model
python tests/test_bdh.py

# Prepare data
python src/data_prep/prepare_arc_dataset.py

# Train model
python experiments/phase1_text_enrichment/code/train.py --clean-start

# Monitor training (separate terminal)
python src/utils/dashboard/live_monitor.py --auto

# Browse all experiments
python src/utils/dashboard/gallery.py --port 8051

# Analyze with instrumented model
python experiments/arc_training/code/analyze_arc_layers.py
```

---

## Architecture Insights

1. **Post-Transformer**: Uses attention without full transformer stack
2. **Hebbian Learning**: Explicit synapse strengthening via multiplication
3. **Sparse Activation**: ReLU gating creates sparse representations
4. **Byte-Level**: 256 vocabulary for flexibility across domains
5. **Consistent Scale**: All models 6 layers × 256 dim × 4 heads for comparability
6. **Instrumentation**: Optional hooks capture internals without overhead

This architecture allows systematic investigation of how layer specialization emerges in response to different task complexities and modalities.
