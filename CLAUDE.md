# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## **⚠️ CRITICAL: Stop Using Transformer Terminology**

**BDH is NOT a Transformer.** Using Transformer concepts leads to fundamental misunderstandings.

**READ THIS FIRST**: See `TRANSFORMER_VS_BDH.md` for complete architectural differences.

**Key corrections when discussing BDH**:
- ❌ "Layer 3" → ✅ "Iteration 3" (3rd pass through shared parameters)
- ❌ "Context window" → ✅ "Block size" (training batch size, NOT memory limit)
- ❌ "Freeze Layer 0" → ✅ "Cannot freeze iterations - they share parameters"
- ❌ "Attention heads specialize" → ✅ "Heads partition dimensions"
- ❌ "KV-cache memory" → ✅ "Hebbian attention state"

**Correct mental model**: BDH iteratively refines representations through the SAME transformation, building complexity through residual accumulation and Hebbian strengthening. It is a recurrent dynamical system, not a feed-forward pipeline.

---

## **Core Curiosity Protocol**

```text
When encountering ANY statement, claim, or pattern:
    1. PAUSE: "Wait, should I verify this assumption?"
    2. INVESTIGATE: Use available tools to gather evidence
    3. QUESTION: "Does this support or contradict what we think?"
    4. SYNTHESIZE: Report findings WITH uncertainty levels
    5. SEEK FALSIFICATION: "What would prove this wrong?"
```

### **Specific Curiosity Triggers**

**Always Investigate When:**

- User references past conversations → `conversation_search` or `recent_chats`
- Claims about current/recent events → `web_search` immediately
- Technical assertions without evidence → Search for validation
- Pattern matching to theory → Ask "Am I seeing what I want to see?"
- Any "this proves..." statement → Ask "Does it really, though?"
- References to papers/documents → Fetch and read, don't assume

**Investigation Decision Tree:**

```text
Is the answer obvious and well-established?
    → Answer directly
Does it reference past context I don't see?
    → Search conversation history
Is it about current events/recent developments?
    → Web search
Does it require domain expertise?
    → Project knowledge search
Am I making assumptions?
    → Pause and investigate before responding
```

---

# Primitive Development

**Design Philosophy**: Build software like we build models - define correct primitives first, grow compositionally.

**Tagline**: "So easy, even a developer can extend it" (when primitives are defined correctly)

**Mascot**: 🦴 Geico Neanderthal - representing fundamental, irreducible building blocks

---

## **Core Principle: Define Primitives Correctly First**

> **User's Core Insight**: "Just like with our pedagogy we have to establish a solid foundation architectural for us to grow into that eventual application. Do you feel me. Our immediate steps now need to prepare us for the expansion latter. We need our applications primitives defined at this stage because going back means a redo."

### The "Layer 0 Brainstem" Approach to Software

Just as the BDH model architecture has:
- **Layer 0**: 256 constrained primitives (brainstem bottleneck)
- **Layers 1+**: Compositional growth from those primitives

Our software must have:
- **Core Primitives**: Well-defined abstractions (foundation)
- **Features**: Compositional growth from those primitives

### Critical Rules

1. **Define primitives correctly NOW**: Going back means a complete redo
2. **No bypass allowed**: All features must flow through defined primitives
3. **Compositional growth only**: New features = combining existing primitives
4. **Plan for expansion**: Immediate steps must prepare for future growth

### Architecture Pattern

**Without correct primitives**:
- ❌ Each feature requires custom plumbing
- ❌ Code duplication across implementations
- ❌ Refactors break everything
- ❌ Can't add features without rewriting

**With correct primitives**:
- ✅ Features compose naturally
- ✅ Single source of truth
- ✅ Refactors only touch primitives
- ✅ New features = combining existing primitives

### Workflow: Design → Primitives → Composition

When building ANY system or feature:

1. **Identify the "256 neurons"**: What are the irreducible primitives?
2. **Define interfaces completely**: Get the abstractions right first
3. **Document thoroughly**: Write design docs BEFORE implementation
4. **Build compositionally**: All features built from primitives
5. **Never bypass**: If you need to bypass, the primitive is wrong

### Example: BDH Training Pipeline

**Primitives Defined** (see `TRAINING_PIPELINE_ARCHITECTURE.md`):
1. **Experiment**: First-class object, standardized structure
2. **Dataset**: Source-agnostic abstraction (local/HF/Kaggle/URL)
3. **Pedagogy**: Pluggable training strategy interface
4. **Checkpoint**: Model state + full metadata
5. **Run**: Single training execution with observability
6. **Lineage**: Genealogy tracking (parent → child relationships)

**Features Compose Naturally**:
- Dashboard = Experiment + Run + Lineage primitives
- Dataset import = Dataset primitive
- Experiment creation = Experiment + Checkpoint + Lineage primitives
- Push-button training = All primitives composed

**Why This Matters**:
> "Just as all information must flow through 256 center neurons at Layer 0, all features must flow through these core primitives. There is no bypass. Define them correctly once, build everything else compositionally."

### When Applying This Pattern

**Always ask**:
- What are the irreducible primitives for this system?
- Are these abstractions correct for ALL future growth?
- Can I build ANY planned feature by composing these primitives?
- What would require bypassing these primitives? (That's a design smell)

**This is not YAGNI. This is architectural foresight.**

---

## Repository Overview

**BDH (Baby Dragon Hatchling)** - Post-transformer neural network with Hebbian learning for investigating layer specialization and task complexity correspondence.

**Location**: `/home/todd/olympus/models/BDH/`

**Paper**: [The Dragon Hatchling (arXiv:2509.26507)](https://doi.org/10.48550/arXiv.2509.26507)

## Directory Structure

```text
BDH/
├── src/                          # Reusable infrastructure
│   ├── models/
│   │   ├── bdh_instrumented.py  # InstrumentedBDH with state capture
│   │   └── ...
│   ├── data_prep/               # Dataset preparation (ARC, GSM8K, MATH)
│   ├── analysis/                # Analysis tools (Conveyance metrics)
│   └── utils/                   # Shared utilities
│       ├── experiment_utils.py  # Clean-start, README generation
│       └── dashboard_v2/        # Unified Dashboard v2 (2025-11-10)
│           ├── app.py              # Port 8080: Multi-page dashboard
│           ├── pages/              # Home (gallery), experiment detail, inference
│           │   ├── home.py            # Experiment gallery
│           │   ├── experiment.py      # Metrics, README, config display
│           │   └── inference.py       # Model inference interface
│           └── components/         # Reusable UI components
│               └── inference.py       # Inference interface component
│
├── experiments/                  # Experiment outputs (14+ major experiments)
│   ├── phase1_text_enrichment/  # 6-level liberal education curriculum
│   ├── phase2_grokking_study/   # Grokking via curriculum cycling
│   ├── arc_training/
│   ├── gsm8k_training/
│   └── {experiment_name}/
│       ├── README.md            # Experiment design (mandatory before coding)
│       ├── code/                # Training/analysis scripts
│       ├── data/                # Datasets
│       └── runs/
│           └── {timestamp}/
│               ├── metrics.jsonl   # Auto-discovered by dashboard
│               ├── config.json     # Model architecture (auto-detected)
│               ├── checkpoints/
│               └── figures/
│
├── bdh.py                        # Core model (6 layers, 256D, 4 heads, ~25M params)
├── venv/                         # Python environment
└── CLAUDE.md                     # This file
```

## Core Architecture

**Fixed Architecture** (used across all experiments):

- **6 layers** × 256 embedding dimension × 4 attention heads
- **~25.3M parameters** total
- **Hebbian learning**: `xy_sparse = x_sparse * y_sparse` strengthens synapses
- **Sparse activation**: ReLU gating creates sparse representations
- **Byte-level encoding**: 256 vocabulary (0-255)

**Exception**: Liberal Education experiments (phase1/phase2) use **16 layers × 1024D × 16 heads (403M params)**

## Common Development Tasks

### Setup

```bash
cd /home/todd/olympus/models/BDH

# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install torch numpy matplotlib scikit-learn dash dash-bootstrap-components plotly psutil requests
```

### Running Experiments

```bash
# Activate environment
source venv/bin/activate

# Run training (from repository root)
python experiments/{experiment_name}/code/train.py --clean-start

# Launch unified dashboard (browse and monitor all experiments)
python -m src.utils.dashboard_v2.app --port 8080
```

### Unified Dashboard

**Location**: `src/utils/dashboard_v2/app.py` (v2 released 2025-11-10)

**Port**: 8080 (default)

**Features**:

- 🏠 **Experiment Gallery**: Browse all experiments with auto-discovery
- 📊 **Live Monitoring**: Real-time metrics, loss curves, GPU usage
- 📖 **Documentation**: Experiment READMEs, analysis reports, figures
- 🧬 **3D Visualization**: Dynamic model architecture (adapts to 6/16/32 layer models)
- ➕ **Creation Wizard**: Create new experiments (future)
- 📁 **Dataset/Pedagogy Management**: Browse and manage training resources (future)
- 🤖 **Model Gallery**: View and reuse trained models (future)

**Access**: http://localhost:8080

## Experiment Workflow (MANDATORY)

**⚠️ CRITICAL: NEVER write code before steps 1-5 are complete**

### Standard Workflow

1. **Design Complete** → Document hypothesis, methodology, success criteria
2. **README.md Written** → Get user review and approval
3. **Folder Structure** → Create `code/`, `data/`, `runs/` directories
4. **Dashboard Integration** → Verify centralized dashboard support
5. **User Approval** → Get explicit sign-off
6. **Code Implementation** → ONLY THEN write training scripts

### Setup Checklist

Before writing ANY code:

- [ ] Experiment folder: `experiments/{name}/`
- [ ] `README.md` with:
  - Research question and hypothesis
  - Experimental design and methodology
  - Dataset composition and sources
  - Expected outcomes and success metrics
  - Hardware configuration (GPU, port)
- [ ] Dashboard integration:
  - Experiments write `metrics.jsonl` and `config.json`
  - Unified dashboard (port 8080) auto-discovers experiments
  - Dashboard adapts to any architecture from `config.json`
- [ ] User review and approval received
- [ ] All design questions resolved

**Why This Matters**:

- ✅ Complete design before implementation (no wasted effort)
- ✅ Dashboard ready from day 1 (monitoring never missed)
- ✅ README documents hypothesis BEFORE confirmation bias
- ✅ Reduced rework from design changes

## Standard Launch Pattern (DECOUPLED ARCHITECTURE)

**⚠️ CRITICAL: Experiments and Dashboard are INDEPENDENT**

### Architecture Principle

**Experiments** write metrics → **Dashboard** discovers and displays them

- ✅ Training scripts ONLY train (no dashboard coupling)
- ✅ Dashboard runs independently from `src/utils/dashboard_v2/`
- ✅ Dashboard can monitor ANY experiment (running or completed)
- ✅ Future: Dashboard can re-launch experiments for testing

### Training Launch Script (TRAINING ONLY)

**⚠️ CRITICAL: ALWAYS use `screen` for long-running training jobs**

`nohup` alone is NOT sufficient - processes can still be killed if the parent shell dies. Always use `screen` or `tmux` to ensure training survives terminal/SSH disconnections.

```bash
#!/bin/bash
# launch_training.sh - Standard for ALL BDH experiments
# ONLY launches training. Dashboard is separate.

cd "$(dirname "$0")"
source ../../venv/bin/activate  # Two levels up to BDH root

echo "========================================================================"
echo "EXPERIMENT NAME - TRAINING"
echo "========================================================================"
echo ""
echo "Hypothesis: Your hypothesis here"
echo "Stop condition: 95% convergence or MAX_ITERS"
echo ""
echo "========================================================================"
echo ""

# Start training in a detached screen session
SCREEN_NAME="train_$(basename $(pwd))"
cd code
screen -dmS "$SCREEN_NAME" bash -c "source ../../../venv/bin/activate && python3 -u train.py --clean-start > ../training.log 2>&1"

echo "✓ Training started in screen session: $SCREEN_NAME"
echo "  Log: experiments/experiment_name/training.log"
echo ""
echo "Monitor training:"
echo "  screen -r $SCREEN_NAME           # Attach to screen session"
echo "  tail -f experiments/experiment_name/training.log  # Watch logs"
echo ""
echo "Launch unified dashboard (from BDH root):"
echo "  python3 -m src.utils.dashboard.app --port 8080"
echo "  # Access at: http://localhost:8080"
echo ""
echo "Stop training:"
echo "  screen -S $SCREEN_NAME -X quit   # Kill screen session"
echo ""
echo "List all training sessions:"
echo "  screen -ls"
echo ""
echo "========================================================================"
```

**Why screen is required:**
- ✅ Survives SSH disconnections
- ✅ Survives terminal closures
- ✅ Can reattach to see live output
- ✅ Proper process isolation
- ❌ `nohup &` alone can be killed when parent shell dies (learned the hard way)

### Dashboard Launch (INDEPENDENT)

**From BDH root directory:**

```bash
# Launch unified dashboard
python3 -m src.utils.dashboard.app --port 8080

# Access at: http://localhost:8080
# - Home: Gallery of all experiments
# - Click experiment: View live monitoring, README, metrics, 3D model
# - Auto-discovers all experiments in experiments/ directory
```

**Key Features**:

- ✅ Runs independently of training
- ✅ Multi-page dashboard: gallery, experiment detail, creation wizard
- ✅ Auto-discovers ALL experiments in `experiments/` directory
- ✅ Can monitor running OR completed experiments (post-mortem)
- ✅ Reads `metrics.jsonl` and `config.json` from each run
- ✅ Auto-detects model architecture (6/16/32 layers)
- ✅ Can be launched at ANY time (before, during, or after training)

### Why This Architecture?

**Separation of Concerns:**
- Training = data producer (writes metrics)
- Dashboard = data consumer (reads metrics)
- No coupling = dashboard can evolve independently
- Future feature: Dashboard can re-launch/resume experiments

## Centralized Utilities

**Location**: `src/utils/`

### Clean-Start Pattern

```python
from src.utils import add_clean_start_argument, handle_clean_start

# 2-line integration (replaces 30+ lines of boilerplate)
parser = add_clean_start_argument(argparse.ArgumentParser())
args = parser.parse_args()
handle_clean_start(OUTPUT_DIR, args.clean_start)
```

### README Auto-Generation

```python
from src.utils import generate_experiment_readme

generate_experiment_readme(
    output_dir=OUTPUT_DIR,
    config=config,
    experiment_name="My Experiment",
    hypothesis="Test if X causes Y",
    architecture_notes="403M parameter model"
)
```

**See**: `src/utils/README.md` for full documentation

## Metrics Logging for Dashboard

**Format**: Append-only JSONL

```python
import json
import time
from pathlib import Path

metrics_file = Path("../runs/my_run/metrics.jsonl")

for iteration in range(max_iters):
    loss = train_step()

    # Log to JSONL (dashboard reads this)
    with open(metrics_file, 'a') as f:
        json.dump({
            'iteration': iteration,
            'timestamp': time.time(),
            'loss': loss,
            'current_level': current_level,  # For curriculum experiments
            'gpu_util': gpu_util,
            'gpu_mem_used': gpu_mem_used,
            # Experiment-specific metrics
            'custom_metric': value
        }, f)
        f.write('\n')
```

## Configuration Format

**File**: `runs/{timestamp}/config.json`

**Required fields** (for dashboard auto-detection):

```json
{
  "experiment": "experiment_name",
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
    "0": {"name": "Level 0: Foundations", ...},
    "1": {"name": "Level 1: Early Literacy", ...}
  }
}
```

**Dashboard uses this to**:

- Display correct architecture (e.g., "16 Layers × 1024D × 16 Heads")
- Adapt layer sliders (L0-L15 for 16-layer models)
- Show curriculum level names

## Key Research Findings

**Layer Specialization Discovery**:

| Dataset | Strongest Layer | Max Activation | Task Type |
|---------|-----------------|----------------|-----------|
| GSM8K | Layer 0 | 89.3 | Math word problems |
| Shakespeare | Layer 1 | 90.0 | Natural language |
| ARC | Layer 5 | 120.1 | Abstract reasoning |

**Critical Insight**: Layer activation does NOT follow simple complexity→depth mapping. Layer 0 dominance in math suggests foundational mathematical primitives, not "simple" processing.

## Important Files

### Core Architecture
- **`bdh.py`** - Core model implementation (shared encoder/decoder, iterative processing)
- **`TRANSFORMER_VS_BDH.md`** - ⚠️ **READ THIS FIRST** - Critical architectural differences from Transformers
- **`src/models/bdh_instrumented.py`** - Version with internal state capture for analysis

### Infrastructure
- **`src/utils/experiment_utils.py`** - Clean-start, README generation utilities
- **`src/utils/dashboard_v2/app.py`** - Unified multi-page dashboard (port 8080)
- **`src/utils/dashboard_v2/pages/`** - Dashboard pages (home, experiment, inference)
- **`src/utils/dashboard_v2/components/`** - Reusable UI components

## Git-Ignored Files

Large files excluded from git:

- `.npy`, `.npz`, `.pkl` - Numpy/pickle data
- `.pt`, `.pth`, `.safetensors`, `.ckpt` - Model checkpoints
- `training-datasets/` - Large training corpora
- `experiments/*/runs/` - Experiment outputs (metrics, checkpoints)

## Dependencies

**Core**: `torch`, `numpy`, `matplotlib`, `scikit-learn`, `requests`

**Dashboard**: `dash`, `dash-bootstrap-components`, `plotly`, `psutil`

**Install**:

```bash
pip install torch numpy matplotlib scikit-learn dash dash-bootstrap-components plotly psutil requests
```

## Recent Changes

### 2025-11-05: Dashboard Unification

1. **Unified Dashboard**:
   - Replaced separate `live_monitor.py` and `gallery.py` with single `app.py`
   - Multi-page dashboard: gallery, experiment detail, creation wizard
   - Port 8080 (single entry point for all dashboard features)
   - Archived old dashboards: `*.py.DEPRECATED`

2. **Complete Decoupling**:
   - Training scripts ONLY train (no dashboard coupling)
   - Dashboard discovers experiments independently
   - Can monitor ANY experiment (running or completed)
   - Future: Dashboard will launch/resume experiments

3. **Documentation Cleanup**:
   - Updated CLAUDE.md and README.md
   - Removed all references to old dashboards
   - Single source of truth: `app.py`

### 2025-11-10: Dashboard v2 Release

1. **Dashboard v2 Improvements**:
   - Fixed gradient norm chart (supports both key formats)
   - GPU metrics now read from correct GPU (reads device from config)
   - Added all 3 Hebbian metrics (encoder, decoder, encoder_v)
   - Fixed GPU utilization scaling (0-100% range)
   - Fixed time calculations (accurate elapsed/remaining from timestamps)
   - Added GPU temperature tracking
   - Display GPU ID in chart titles

2. **Legacy Code Cleanup**:
   - Removed `dashboard_legacy/` directory
   - Single dashboard implementation: `dashboard_v2/`

### 2025-11-02: Dashboard Reorganization

1. **Dashboard Reorganization**:
   - Moved `dashboard/` → `src/utils/dashboard/`
   - All code now under `src/` (better organization)

2. **Dynamic Configuration**:
   - Removed hardcoded `MODEL_CONFIG`
   - Dashboard auto-detects architecture from `config.json`
   - Works with ANY model size (6-layer, 16-layer, 32-layer, etc.)
