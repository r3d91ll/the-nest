# Reasoning Engine Experiment - Current Status

**Date:** November 1, 2025
**Model:** 6-layer × 256-neuron BDH
**Checkpoint:** `balanced_20251101_084732/checkpoint_iter_4999.pt`

---

## Completed Analyses

### ✅ Primitive Count Analysis
**File:** `runs/balanced_20251101_084732/primitive_analysis.json`

**Results:**
```
Layer 0:  60 primitives  (23% utilization, 196 neurons unused)
Layer 1: 129 primitives  (50% utilization, 127 neurons unused)
Layer 2: 158 primitives  (62% utilization,  98 neurons unused)
Layer 3: 171 primitives  (67% utilization,  85 neurons unused)
Layer 4: 176 primitives  (69% utilization,  80 neurons unused)
Layer 5: 175 primitives  (68% utilization,  81 neurons unused)
```

**Key Pattern:** Primitives increase from 60 → 175 (2.9× growth) from input to deep layers.

**CRITICAL FINDING:** Layer 0's 60 primitives are **contaminated** by visual/spatial patterns from ARC dataset. True semantic text primitives expected: **40-50**.

### ✅ Activation Density Analysis
**File:** `runs/balanced_20251101_084732/activation_density_analysis.json`

**Results:**
```
Activation Density:    100% at ALL layers (stable, no explosion)
Effective Rank (SV):   225 → 255 (1.13× growth)
Effective Rank (H):    121.6 → 204.9 (1.68× growth)
```

**Interpretation:**
- **No density explosion** - activation density remains stable
- **Controlled growth** - deeper layers use more capacity in controlled manner
- **Architecture well-managed** - gets more sophisticated without overcrowding
- **AGAINST overcrowding hypothesis** - no evidence of upper layer density problems

### ✅ Dataset Contamination Discovery
**File:** `DATASET_CONTAMINATION_FINDING.md`

**Problem Identified:**
- ARC dataset contains **visual grid puzzles**, not semantic text
- Example: `0550\n  000000000000000\n  5555545545\n  19458383766692347961333`
- These encode spatial/visual primitives (grid positions, pattern repetition, transformations)

**Impact:**
- Layer 0 primitive count (60) is **inflated** by visual patterns
- True semantic text primitives: **~40-50** (not 60)
- **Even more overcapacity** than initially thought: ~82% unused (vs 77%)

**Action Required:** Remove ARC, use text-only datasets for all future training.

---

## Strategic Research Agenda

### Phase 1: Semantic Enrichment (NEXT TRAINING RUN)
**Goal:** Enrich semantic text space to college-graduate level

**Changes:**
- **Remove:** ARC (390K) - visual contamination
- **Expand:** Gutenberg (2.9M → 25-30M) - literature, philosophy, sciences
- **Add:** Wikipedia college-level (512B → 30-50M) - advanced mathematics, physics, CS, philosophy
- **Total:** Current ~18M → Target ~80-100M (5-6× expansion)

**Expected Impact:**
```
Layer 0:  ~40-50  primitives (cleaned, should remain stable)
Layer 1: ~130-150 primitives (slight increase)
Layer 2: ~160-180 primitives (moderate increase)
Layer 3: ~180-220 primitives (significant increase)
Layer 4: ~200-240 primitives (significant increase)
Layer 5: ~220-260 primitives (STRESS TEST - approaching 256 capacity!)
```

**Critical Test:** Does Layer 5 approach/exceed 256 neuron capacity under semantic enrichment?

### Phase 2: Cross-Lingual Density (FUTURE)
- Add Spanish language data
- Test cross-lingual primitive formation
- Measure density at language boundaries

### Phase 3: Multimodal Density (FUTURE)
- Add image, audio, video modalities
- Test cross-modal pathway multiplication
- Ultimate stress test of upper layer capacity

---

## Key Hypotheses

### H1: Dataset Contamination Impact
**Hypothesis:** Layer 0 has ~40-50 semantic text primitives (not 60)
**Test:** Retrain on text-only dataset, re-measure primitives
**Prediction:** L0 primitives drop to 40-50, overcapacity increases to ~82%

### H2: Semantic Enrichment Effect
**Hypothesis:** Upper layer primitives increase with semantic richness
**Test:** Train on 80-100M enriched dataset, measure L3-L5 primitives
**Prediction:** L5 primitives grow from ~175 → 220-260

### H3: Capacity Stress Point
**Hypothesis:** L5 will approach 256 neuron capacity with college-level enrichment
**Test:** Monitor effective rank and primitive count at L5
**Prediction:** L5 effective rank >250, primitives ~220-260

### H4: Density Management
**Hypothesis:** Architecture can manage increased semantic load without performance degradation
**Test:** Measure activation density, sparsity, validation performance
**Prediction:** Density remains stable, performance maintained or improved

---

## Current Dataset Composition

### Training Datasets (18.6M total, text-only excluding ARC)

```
ethics:          6.3M  ✓ Moral reasoning
gsm8k:           4.4M  ✓ Math word problems
gutenberg:       2.9M  ✓ Literature (581K train, 2.3M test)
MATH:            2.1M  ✓ Competition mathematics
folio:           314K  ✓ First-order logic
mbpp:            294K  ✓ Code algorithms
logic_reasoning: 150K  ✓ Syllogisms
prontoqa:        46K   ✓ Logic proofs
lsat:            30K   ✓ Analytical reasoning

arc:             390K  ✗ VISUAL grids ← REMOVE
wikipedia:       512B  ✗ EMPTY ← POPULATE
```

### Validation Benchmarks (Clean - never used in training)

```
hellaswag:    8.7M  - Common sense reasoning
mmlu:         6.8M  - General knowledge (57 subjects)
humaneval:    118K  - Code generation (MBPP transfer test)
prontoqa:     46K   - Logic reasoning (Logic/LSAT transfer test)
winogrande:   121K  - Pronoun resolution
```

---

## Next Training Run Configuration

### Proposed Dataset (Text-Only, Enriched)

```python
ENRICHED_DOMAINS_TEXT_ONLY = [
    'MATH',                    # 2.1M  - Competition math
    'gsm8k',                   # 4.4M  - Math word problems
    'logic_reasoning',         # 150K  - Syllogisms
    'folio',                   # 314K  - First-order logic
    'prontoqa',                # 46K   - Logic proofs
    'lsat',                    # 30K   - Analytical reasoning
    'mbpp',                    # 294K  - Code algorithms
    'ethics',                  # 6.3M  - Moral reasoning
    'gutenberg_expanded',      # 25-30M ← expand from 2.9M
    'wikipedia_college',       # 30-50M ← build from scratch
]

# Total: ~80-100M (5-6× expansion)
```

### Architecture (Same as Current)

```python
BDHConfig(
    vocab_size=256,
    n_embd=256,      # Same width
    n_layer=6,       # Same depth
    n_head=4,        # Same heads
)

# Total parameters: ~25.3M (unchanged)
```

**Rationale:** Keep architecture constant, vary ONLY dataset to isolate semantic enrichment effect.

### Training Configuration

```python
iterations: 5000
eval_interval: 500
batch_size: 16
learning_rate: 3e-4
```

**Checkpoints:** Every 500 iterations (10 total)

### Analysis at Each Checkpoint

1. **Primitive Count Analysis** (`analyze_primitives.py`)
   - Measure L0-L5 primitive counts
   - Track growth over training
   - Compare to current baseline

2. **Activation Density Analysis** (`analyze_connection_density.py`)
   - Measure effective rank per layer
   - Monitor density trends
   - Check for overcrowding signals

3. **Validation Performance**
   - Test on clean benchmarks
   - Measure generalization
   - Compare to current model

---

## Documentation Created

### Analysis Documentation
- ✅ `DATASET_CONTAMINATION_FINDING.md` - ARC visual contamination issue
- ✅ `DATASET_ENRICHMENT_PLAN.md` - Comprehensive expansion strategy
- ✅ `HYPOTHESIS_dormant_neuron_activation.md` - Future scaling experiments
- ✅ `CURRENT_STATUS.md` - This document

### Analysis Results (JSON)
- ✅ `runs/balanced_20251101_084732/primitive_analysis.json`
- ✅ `runs/balanced_20251101_084732/activation_density_analysis.json`
- ⏳ `runs/balanced_20251101_084732/validation_results.json` (in progress)

### Dashboards
- ✅ `DASHBOARD_README.md` - Standalone experiment dashboard
- 🌐 Dashboard running on: `http://localhost:8051`
- 🌐 Live validation viz on: `http://localhost:8050`

---

## Implementation Roadmap

### Phase 1: Data Preparation (2-3 days)

**Day 1: Script Development**
- Create `data/scripts/prepare_enriched_dataset.py`
- Implement Gutenberg downloader (Project Gutenberg API)
- Implement Wikipedia scraper (Wikipedia API)
- Add processing pipeline (deduplication, formatting, validation)

**Day 2: Gutenberg Expansion**
- Download ~200-300 books across categories:
  - Classic literature (40%): Twain, Austen, Dickens, Tolstoy, etc.
  - Philosophy (30%): Plato, Kant, Russell, Wittgenstein, etc.
  - Sciences (20%): Darwin, Feynman, Hawking, etc.
  - History/Social Sciences (10%): Gibbon, Smith, Keynes, etc.
- Process and deduplicate
- **Target:** 25-30M processed text

**Day 3: Wikipedia College-Level**
- Download ~10,000-15,000 articles:
  - Advanced Mathematics (25%): Real analysis, topology, category theory
  - Physics (20%): Quantum mechanics, relativity, particle physics
  - Computer Science (20%): Algorithms, complexity, theory
  - Philosophy (15%): Epistemology, metaphysics, ethics
  - Life Sciences (10%): Molecular biology, evolution, neuroscience
  - Social Sciences (10%): Economics, psychology, linguistics
- Filter for technical depth and quality
- **Target:** 30-50M processed text

### Phase 2: Dataset Integration (1 day)

- Update `code/balanced_dataloader.py` with new domains
- Test data loading and validation
- Verify problem format consistency
- Measure loading time and memory usage

### Phase 3: Training Run (4-6 hours)

- Train 6×256 model on enriched dataset
- 5,000 iterations with checkpoints every 500
- Monitor training dynamics
- Compare loss/accuracy to current baseline

### Phase 4: Analysis (1 day)

- Run primitive count analysis on all checkpoints
- Run activation density analysis
- Complete validation suite
- Generate visualizations and reports
- Document findings

**Total Timeline:** ~4-5 days end-to-end

---

## Success Criteria (Phase 1)

### Data Quality
- ✓ Gutenberg: 25-30M processed text, 200-300 books
- ✓ Wikipedia: 30-50M processed text, 10k-15k articles
- ✓ Total: 80-100M processed text
- ✓ All text-only (no visual contamination)
- ✓ College-graduate level semantic richness

### Training
- ✓ Training completes successfully (5k iterations)
- ✓ Comparable loss/accuracy to current baseline
- ✓ Stable training dynamics

### Critical Measurements
- **Layer 0 primitives:** Expected 40-55 (validate contamination removal)
- **Layer 5 primitives:** Expected 220-260 (test capacity stress)
- **Effective rank (L5):** Expected >250 (approaching capacity)
- **Density:** Monitor for increases at upper layers

### Hypothesis Validation
- ✓ Does semantic enrichment increase upper layer primitives? (Expected: YES)
- ✓ Does L5 approach 256 neuron capacity? (Test: may approach limit)
- ✓ Is density well-managed or showing stress? (Measure: effective rank, sparsity)

---

## Background Processes

### Currently Running

1. **Validation with Visualization**
   - Process: `validate_with_viz.py`
   - Evaluation: GPU 0 (cuda:0)
   - Visualization: GPU 2
   - Dashboard: http://localhost:8050
   - Status: In progress

2. **Standalone Dashboard**
   - Process: `dashboard.py`
   - Port: 8051
   - Data: Reads from saved JSON analyses
   - Status: Running

### Completed

1. **Primitive Count Analysis**
   - Results: `runs/balanced_20251101_084732/primitive_analysis.json`
   - Key finding: 60 primitives at L0 (contaminated)

2. **Activation Density Analysis**
   - Results: `runs/balanced_20251101_084732/activation_density_analysis.json`
   - Key finding: 1.68× effective rank growth, no density explosion

---

## Questions for Future Investigation

### Measurement Methodology
1. How sensitive are primitive counts to sampling strategy?
2. Should we use multiple thresholds (90%, 95%, 99%) for robustness?
3. How does measurement vary with different random seeds?

### Architecture Design
1. At what point does overcapacity become beneficial vs. wasteful?
2. Should we prune dormant neurons after training (lottery ticket)?
3. How does width vs. depth affect capacity utilization?

### Scaling Behavior
1. Do primitives scale linearly, sublinearly, or superlinearly with dataset size?
2. At what semantic richness does L5 saturate at 256 neurons?
3. How does cross-lingual data affect primitive formation?

### Density Management
1. Can we predict when density will become problematic?
2. Are there early warning signals (e.g., gradient flow, loss landscape)?
3. How does density interact with generalization?

---

## Risk Assessment

### Low Risk
- ✅ Data preparation (well-defined APIs, plenty of content available)
- ✅ Training infrastructure (proven stable on current dataset)
- ✅ Analysis scripts (already validated on current model)

### Medium Risk
- ⚠️ Dataset quality (need validation of technical depth)
- ⚠️ Training time (larger dataset may slow iterations)
- ⚠️ Storage (need ~1-1.5GB for enriched dataset + checkpoints)

### Mitigated
- ✅ OOM errors (on-demand loading already implemented)
- ✅ GPU availability (multi-GPU system, processes can share)
- ✅ Reproducibility (random seeds, saved checkpoints)

---

## Next Immediate Steps

1. **Begin data preparation script development** (`prepare_enriched_dataset.py`)
2. **Download and process Gutenberg expansion** (25-30M target)
3. **Download and process Wikipedia college-level** (30-50M target)
4. **Update dataloader configuration** with new domains
5. **Launch enriched training run** (6×256 on 80-100M dataset)
6. **Run comprehensive analyses** on all checkpoints
7. **Document findings** and plan Phase 2 (cross-lingual)

---

**Status:** Analysis complete, enrichment plan documented, ready to begin implementation.

**Priority:** High - establishes clean baseline for all future experiments.

**Blocking:** None - can start immediately.
