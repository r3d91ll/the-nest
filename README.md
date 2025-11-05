# BDH (Baby Dragon Hatchling)

**Original BDH Paper**: [The Dragon Hatchling (arXiv:2509.26507)](https://doi.org/10.48550/arXiv.2509.26507)

Post-transformer neural network architecture with Hebbian learning, designed to study layer specialization and task complexity correspondence.

---

## Research Focus

This repository contains experimental code exploring:

1. **Original Hypothesis**: Task Complexity-Layer Specialization - different task complexities activate different layers in predictable patterns
2. **Current Focus**: Curriculum-induced grokking in multimodal learning with rapid progression pedagogy

**Current Status**:
- ✅ Phase 1: Liberal Education curriculum (running on GPU0)
- 🔧 Phase 2: Grokking study with unified dataset approach (GPU1 reserved)

---

## Repository Structure

```
BDH/
├── docs/                        # Documentation
│   ├── hypothesis/              # Core hypothesis documentation
│   ├── results/                 # Analysis results and comparisons
│   ├── daily-logs/              # Progress logs
│   └── archive/                 # Older/superseded documents
│
├── src/                         # CENTRALIZED TOOLING (reusable infrastructure)
│   ├── models/                  # Model architectures (bdh_instrumented.py, etc.)
│   ├── training/                # Training scripts (archived experiments)
│   ├── analysis/                # Analysis tools (Conveyance metrics, layer stats)
│   ├── data_prep/               # Dataset preparation (ARC, GSM8K, MATH)
│   ├── experiments/             # Experimental analysis code
│   └── utils/                   # SHARED UTILITIES (all experiments use these)
│       ├── experiment_utils.py  # Clean-start, README generation, config helpers
│       └── dashboard/           # UNIFIED DASHBOARD (independent of experiments)
│           ├── app.py           # Multi-page dashboard (port 8080)
│           ├── pages/           # Gallery, experiment detail, create wizard
│           └── components/      # Dashboard components (metrics, 3D viz, config)
│
├── experiments/                 # EXPERIMENT OUTPUTS (data producers)
│   ├── phase1_text_enrichment/  # Liberal education curriculum (RUNNING)
│   ├── phase2_grokking_study/   # Grokking study (PENDING)
│   ├── pedagogical_curriculum_control/  # Control: No layer 0 constraint (NEW)
│   ├── math_competition/        # Original hypothesis testing (ARCHIVED)
│   └── {experiment_name}/       # Standard structure:
│       ├── README.md            #   - Hypothesis, methodology, success criteria
│       ├── launch_training.sh   #   - Training ONLY (no dashboard coupling)
│       ├── code/                #   - train.py and analysis scripts
│       │   └── train.py         #   - Writes metrics.jsonl and config.json
│       ├── data/                #   - Datasets (local or symlinks)
│       └── runs/                #   - Training outputs (auto-discovered by dashboard)
│           └── {timestamp}/
│               ├── metrics.jsonl   # Dashboard reads this
│               ├── config.json     # Dashboard auto-detects architecture
│               ├── checkpoints/    # Model checkpoints (every 1000 iters)
│               └── figures/        # Generated visualizations
│
├── scripts/                     # Utility scripts
├── tests/                       # Test files
├── training-datasets/           # (gitignored) Training data
├── results*/                    # (gitignored) Training results
└── venv/                        # (gitignored) Python environment
```

**Key Architectural Principles**:
- **`src/`** = Reusable primitives (models, utils, dashboard)
- **`experiments/`** = Data producers (write metrics, write config)
- **`src/utils/dashboard/`** = Data consumers (read metrics, display)
- **NO COUPLING**: Experiments don't know about dashboard, dashboard discovers experiments

---

## Quick Start

### Setup

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install torch numpy matplotlib scikit-learn requests

# Set PYTHONPATH to repository root
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
```

### Running Experiments

**⚠️ IMPORTANT: Experiments and Dashboard are DECOUPLED**

Experiments ONLY launch training. Dashboard runs independently.

```bash
# ═══════════════════════════════════════════════════════════════════
# TRAINING (launches training ONLY)
# ═══════════════════════════════════════════════════════════════════

# Phase 1: Liberal Education Curriculum
cd experiments/phase1_text_enrichment
./launch_training.sh

# Phase 2: Grokking Study
cd experiments/phase2_grokking_study
./launch_training.sh

# Pedagogical Curriculum Control
cd experiments/pedagogical_curriculum_control
./launch_training.sh

# ═══════════════════════════════════════════════════════════════════
# UNIFIED DASHBOARD (independent, runs from BDH root)
# ═══════════════════════════════════════════════════════════════════

# Launch unified dashboard (auto-discovers all experiments)
python3 -m src.utils.dashboard.app --port 8080

# Access at: http://localhost:8080
# - Home page: Gallery of all experiments
# - Click experiment: Live monitoring, README, metrics, 3D visualization
# - Auto-discovers running and completed experiments

# ═══════════════════════════════════════════════════════════════════
# ARCHIVED EXPERIMENTS (Original Hypothesis Testing)
# ═══════════════════════════════════════════════════════════════════
python src/training/train_instrumented.py      # Shakespeare
python src/training/train_instrumented_arc.py  # ARC
python src/training/train_gsm8k.py             # GSM8K
```

---

## Current Experiments

### Phase 1: Liberal Education Curriculum (RUNNING)
**Status**: Active training on GPU0
**Model**: 16 layers × 1024D × 16 heads (403M parameters)
**Approach**: Unified 6-level curriculum with progressive sampling weights
**Duration**: ~7-10 days

**Curriculum Levels**:
- Level 0: Foundational logic (arithmetic, visual reasoning, audio, images)
- Level 1: Building complexity (multi-digit ops, OS commands)
- Level 2: Abstraction with code (pre-algebra + Python)
- Level 3: Symbolic manipulation (algebra + Python)
- Level 4: Advanced math (pre-calculus + Python)
- Level 5: Higher-order math (calculus/statistics + Python)

**Key Innovation**: Unified dataset approach - all levels loaded simultaneously, sampled according to curriculum weights

### Phase 2: Grokking Study (PENDING)
**Status**: Design complete, awaiting implementation
**Model**: Same as Phase 1 (403M parameters)
**Approach**: Extended training (7-10 days) to induce grokking
**Datasets**: Phase 1 + 100% ARC benchmark + OS commands + rapid math progression

**Research Question**: Does extended curriculum cycling induce grokking - a phase transition from memorization to true cross-modal reasoning?

**Grokking Detection** (5 criteria):
1. Generalization gap collapse (val_loss - train_loss < 0.05)
2. Plateau → sudden drop pattern (>30% reduction)
3. Sustained improvement trend
4. Cross-modal transfer improvement
5. Statistical stability

See `experiments/phase2_grokking_study/README.md` for full design.

---

## Key Findings (Original Hypothesis Testing)

### Three-Dataset Comparison

| Dataset | Strongest Layer | Max Activation | Task Type |
|---------|----------------|----------------|-----------|
| **GSM8K** | **Layer 0** | **89.3** | Mathematical word problems |
| **Shakespeare** | **Layer 1** | **90.0** | Natural language syntax |
| **ARC** | **Layer 5** | **120.1** | Abstract spatial reasoning |

**Critical Discovery**: Layer activation does NOT follow a simple complexity → depth mapping. GSM8K's Layer 0 dominance suggests it may represent foundational mathematical primitives rather than "simple" processing.

**Hypothesis Status**:
- ✅ H1 Validated: Layer-specific feature emergence confirmed
- ⚠️ H2 Partial: Task-layer correspondence exists but NOT linear
- ✅ H3 Validated: Domain-specific patterns (no universal features)

See `docs/results/HYPOTHESIS_VALIDATION_RESULTS.md` for full analysis.

---

## Next Steps

**Ongoing Research**: Testing if Layer 0 represents **foundational math primitives**:

1. ✅ Generated simple arithmetic benchmark (10,000 expressions)
2. ⏳ Train BDH on pure arithmetic
3. ⏳ Compare activation to GSM8K
4. ⏳ Validate revised hypothesis

See `docs/hypothesis/FOUNDATIONAL_MATH_BENCHMARK_PLAN.md` for details.

---

## Model Architecture

**BDH**: Post-transformer architecture with Hebbian learning

### Original Configuration (Hypothesis Testing)
- 6 layers, 256 dimensions, 4 attention heads
- Byte-level encoding (vocab_size=256)
- Total parameters: ~25M

### Current Configuration (Phase 1 & 2)
- 16 layers, 1024 dimensions, 16 attention heads
- Byte-level encoding (vocab_size=256)
- Total parameters: 403M
- Hebbian synapse strengthening: `xy_sparse = x_sparse * y_sparse`

---

## Unified Dashboard

**Location**: `src/utils/dashboard/app.py` (centralized tooling)

**Port**: 8080 (single entry point)

**Architecture**: Multi-page web application that discovers and monitors all experiments

**Pages**:
1. **Home** (/) - Experiment gallery with auto-discovery
2. **Experiment Detail** (/experiment/<name>) - Live monitoring, README, metrics, 3D model
3. **Create** (/create) - Experiment creation wizard (future)
4. **Datasets** (/datasets) - Dataset management (future)
5. **Pedagogies** (/pedagogies) - Pedagogy management (future)
6. **Models** (/models) - Model gallery (future)

**Features**:
- ✅ **Independent**: Runs separately from training (complete decoupling)
- ✅ **Post-mortem**: Can monitor completed experiments
- ✅ **Auto-discovery**: Finds ALL experiments in `experiments/` directory
- ✅ **Dynamic**: Detects model architecture from `config.json` (6/16/32 layers)
- ✅ Real-time metrics (loss, GPU usage, cross-modal alignment)
- ✅ 3D model visualization with layer-wise statistics
- ✅ Curriculum weight progression tracking
- ✅ Grokking detection metrics (5 criteria visualization)
- ✅ Experiment README display
- ✅ Multi-page navigation (gallery → detail → create)

**Usage** (from BDH root):
```bash
# Launch unified dashboard
python3 -m src.utils.dashboard.app --port 8080

# Access at: http://localhost:8080
# - Home: Browse all experiments
# - Click experiment: View live monitoring, README, and visualizations
```

**Integration**:
- Experiments write: `runs/{timestamp}/metrics.jsonl` and `config.json`
- Dashboard reads: auto-discovers all experiments
- No coupling: experiments don't know about dashboard
- Future: Dashboard will launch/resume experiments

---

**Status**: Active research (November 2025)
**Last Updated**: 2025-11-05
