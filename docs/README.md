# BDH Documentation

**Organized**: 2025-11-04

This directory contains all BDH project documentation organized by type.

## Quick Navigation

### 📐 Architecture
System design and infrastructure documentation.

- **[Training Pipeline Architecture](architecture/TRAINING_PIPELINE_ARCHITECTURE.md)** - Training primitives and infrastructure
- **[Character Encoding](architecture/CHARACTER_ENCODING.md)** - Fixed vocabulary tokenizer (sequential IDs, not UTF-8 bytes)
- **[Dashboard Architecture](architecture/EXPERIMENT_DASHBOARD_ARCHITECTURE.md)** - Centralized monitoring system
- **[Codebase Structure](architecture/CODEBASE_STRUCTURE.md)** - Repository organization
- **[Layer 0 Primitive Constraint](architecture/LAYER0_PRIMITIVE_CONSTRAINT.md)** - Layer 0 bottleneck design
- **[Layered Grokking Strategy](architecture/LAYERED_GROKKING_STRATEGY.md)** - Grokking approach

### 🔬 Research Findings
Experimental results and analysis reports.

- **[Phase 1 Primitive Analysis](research/PHASE1_PRIMITIVE_ANALYSIS_RESULTS.md)** - Early curriculum findings
- **[Phase 2 Grokking Comparison](research/PHASE2_PARTIAL_GROKKING_COMPARISON.md)** - Partial grokking results
- **[Cross-Modal Analysis](research/CROSSMODAL_ANALYSIS.md)** - Multi-modal learning findings
- **[Architecture Verification](research/ARCHITECTURE_VERIFICATION_REPORT.md)** - Model validation results

### 📊 Results
Experimental results and comparisons.

- See `results/` for dataset comparisons and validation results

### 💡 Hypothesis
Theoretical frameworks and predictions.

- See `hypothesis/` for foundational theories and task-layer specialization hypothesis

### 📅 Daily Logs
Development journal and progress tracking.

- See `daily-logs/` for chronological development notes

### 📦 Archive
Historical documentation and superseded designs.

- See `archive/` for old experiment summaries and deprecated docs

## Documentation Philosophy

Following the "primitives first" approach:

1. **Architecture docs** define the correct abstractions (the "256 neurons")
2. **Research docs** document experimental findings
3. **Experiment-specific docs** live in `experiments/*/README.md`
4. **Root-level docs** are minimal: README.md, CLAUDE.md, LICENSE.md

## What Goes Where

### Keep in Root (`/`)
- `README.md` - Project overview (what, why, how to get started)
- `CLAUDE.md` - AI assistant instructions
- `LICENSE.md` - License information

### Architecture (`docs/architecture/`)
- System design documents
- Infrastructure specifications
- API/interface definitions
- Architectural decision records

### Research (`docs/research/`)
- Experiment results
- Analysis reports
- Findings and discoveries
- Performance comparisons

### Experiments (`experiments/*/`)
- Experiment-specific README.md
- Setup and run instructions
- Results and figures
- Experiment configuration

### Source Code (`src/`)
- Inline docstrings
- Module-level documentation
- API documentation in `__init__.py` files

## Updating Documentation

When you create new documentation:

1. **Is it reusable infrastructure?** → `docs/architecture/`
2. **Is it research findings?** → `docs/research/`
3. **Is it experiment-specific?** → `experiments/*/README.md`
4. **Is it essential project info?** → Root (rarely needed)

## Historical Context

**Before** (scattered):
- 13 markdown files in repository root
- Mix of architecture, research, experiments, and obsolete docs
- No clear organization

**After** (organized):
- 3 essential docs in root
- 5 architecture docs in `docs/architecture/`
- 4 research docs in `docs/research/`
- 1 obsolete doc archived to Acheron

This organization follows the same "primitives first" philosophy applied to code:
define the correct structure once, everything else composes naturally.
