# BDH (Baby Dragon Hatchling)

**Original BDH Paper**: [The Dragon Hatchling (arXiv:2509.26507)](https://doi.org/10.48550/arXiv.2509.26507)

Post-transformer neural network architecture with Hebbian learning, designed to study layer specialization and task complexity correspondence.

---

## Research Focus

This repository contains experimental code for validating the **Task Complexity-Layer Specialization Hypothesis**: that different task complexities activate different layers in predictable patterns.

**Current Status**: Hypothesis under revision after testing 3 datasets (Shakespeare, ARC, GSM8K).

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
├── experiments/                 # Experiment outputs (analysis docs)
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
# 1. Prepare datasets
python src/data_prep/prepare_gsm8k_dataset.py
python src/data_prep/prepare_arc_dataset.py

# 2. Train models
python src/training/train_instrumented.py      # Shakespeare
python src/training/train_instrumented_arc.py  # ARC
python src/training/train_gsm8k.py             # GSM8K

# 3. Analyze layer patterns
python src/analysis/analyze_arc_layers.py
python src/analysis/analyze_gsm8k_layers.py
```

---

## Key Findings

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

- 6 layers, 256 dimensions, 4 attention heads
- Hebbian synapse strengthening: `xy_sparse = x_sparse * y_sparse`
- Byte-level encoding (vocab_size=256)
- Total parameters: ~25M

---

**Status**: Active research (October 2025)
**Last Updated**: 2025-10-31
