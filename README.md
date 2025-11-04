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
├── src/                         # Source code
│   ├── models/                  # Model architectures
│   ├── training/                # Training scripts
│   ├── analysis/                # Analysis scripts
│   ├── data_prep/               # Dataset preparation
│   └── experiments/             # Experimental analysis code
├── scripts/                     # Utility scripts
├── tests/                       # Test files
├── experiments/                 # Experiment runs and documentation
│   ├── phase1_text_enrichment/  # Liberal education curriculum (RUNNING)
│   ├── phase2_grokking_study/   # Grokking study with unified dataset (PENDING)
│   ├── math_competition/        # Original hypothesis testing (ARCHIVED)
│   └── reasoning_engine/        # Early experiments (ARCHIVED)
├── src/utils/                   # Centralized utilities
│   ├── experiment_utils.py      # Clean-start, README generation
│   └── dashboard/               # Live monitoring dashboard
│       ├── live_monitor.py      # Single experiment monitor
│       ├── gallery.py           # Multi-experiment gallery
│       └── components/          # Dashboard components
├── training-datasets/           # (gitignored) Training data
├── results*/                    # (gitignored) Training results
└── venv/                        # (gitignored) Python environment
```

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

All scripts should be run from the repository root:

```bash
# Current Experiments (Phase 1 & 2)

# Phase 1: Liberal Education Curriculum (RUNNING on GPU0)
cd experiments/phase1_text_enrichment/code
python train_liberal_education.py --clean-start

# Dashboard for Phase 1 (port 8050 or 8049)
python -m src.utils.dashboard.live_monitor --experiment phase1_text_enrichment/runs/liberal_education --port 8050

# Phase 2: Grokking Study (GPU1 reserved)
cd experiments/phase2_grokking_study/code
python train_grokking.py --clean-start

# Dashboard for Phase 2 (port 8051)
python -m src.utils.dashboard.live_monitor --experiment phase2_grokking_study/runs/RUN_NAME --port 8051

# Original Hypothesis Testing (ARCHIVED)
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

## Live Monitoring Dashboard

**Location**: `src/utils/dashboard/`

**Features**:
- Real-time metrics (loss, GPU usage, cross-modal alignment)
- Dynamic architecture detection from config.json
- 3D model visualization with layer-wise statistics
- Curriculum weight progression tracking
- **Phase 2**: Grokking detection metrics (5 criteria visualization)

**Usage**:
```bash
# Monitor any experiment
python -m src.utils.dashboard.live_monitor --experiment EXPERIMENT_PATH --port 8050

# Gallery view (multiple experiments)
python -m src.utils.dashboard.gallery --port 8051
```

See `src/utils/dashboard/INTEGRATION_GUIDE.md` for details.

---

**Status**: Active research (November 2025)
**Last Updated**: 2025-11-02
