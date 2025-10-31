# Dataset Generalization Experiment Plan

**Date**: October 31, 2025
**Goal**: Test whether Neuron 1763's boundary detection is Shakespeare-specific or domain-general

---

## 🎯 Research Question

**Does the same neuron (or pattern) emerge across different training datasets?**

### Hypotheses

**H1: Universal Boundary Detection** (General)
- Same neuron (1763) or same location (Layer 1, Head 2, neuron ~1700-2000 range)
- Correlates with Bayesian surprise regardless of domain
- **Prediction**: Layer 1 always develops boundary detectors, position may vary slightly

**H2: Dataset-Specific Specialization** (Specific)
- Different neurons emerge for different datasets
- Position/pattern varies significantly
- **Prediction**: Code triggers different neuron than prose, etc.

**H3: No Universal Pattern** (Null)
- Boundary detection doesn't emerge consistently
- Architecture-dependent, not learning-dependent
- **Prediction**: Random distribution across training runs

---

## 📊 Experimental Design

### Phase 1: Alternative Dataset Training

**Datasets to Test** (prioritized):

1. **Python Code** (1-2MB, similar size to Shakespeare)
   - Source: GitHub Python repos, cleaned
   - Structure: Functions, classes, docstrings
   - Boundaries: Function defs, class defs, blank lines
   - **Why**: Very different syntax than prose

2. **Wikipedia Articles** (1-2MB)
   - Source: Wiki dumps, article subset
   - Structure: Paragraphs, sections, headers
   - Boundaries: Section breaks, paragraph boundaries
   - **Why**: Structured prose, similar to Shakespeare but modern

3. **News Articles** (1-2MB)
   - Source: News API or corpus
   - Structure: Headlines, paragraphs, quotes
   - Boundaries: Article boundaries, paragraph breaks
   - **Why**: Short-form content, different rhythm

4. **Mixed Domain** (Optional)
   - 50% code + 50% prose
   - Tests multi-domain boundary detection

### Phase 2: Analysis Pipeline

For **each dataset**:

1. **Train BDH** (1000 iterations, same hyperparameters as Shakespeare)
   - Save checkpoints: 200, 400, 600, 800, 1000
   - Monitor loss, sparsity, Hebbian patterns

2. **Run Layer Analysis** (Experiment 1 equivalent)
   - Identify strongest Hebbian layers
   - Compare to Shakespeare: Still Layer 1?

3. **Pattern Decoding** (Experiment 2 equivalent)
   - Top 50 activations per batch × 20 batches
   - Which neurons dominate?
   - Is there a "Neuron 1763 equivalent"?

4. **Bayesian Surprise Test** (Experiment 5 equivalent)
   - Measure correlation with per-token loss
   - Fire vs no-fire comparison
   - Test if dominant neuron correlates with surprise

5. **Cross-Dataset Comparison**
   - Neuron ID stability
   - Layer/head consistency
   - Surprise correlation strength

---

## 🔬 Metrics to Compare

### Neuron Identity

| Dataset | Dominant Neuron | Layer | Head | % of Strong Acts |
|---------|----------------|-------|------|------------------|
| Shakespeare | 1763 | 1 | 2 | 65.5% |
| Python | ? | ? | ? | ? |
| Wikipedia | ? | ? | ? | ? |
| News | ? | ? | ? | ? |

### Bayesian Surprise Correlation

| Dataset | Fire Mean Loss | No-Fire Mean Loss | Ratio | p-value |
|---------|---------------|-------------------|-------|---------|
| Shakespeare | 2.81 | 2.23 | 1.26x | 1.73e-22 |
| Python | ? | ? | ? | ? |
| Wikipedia | ? | ? | ? | ? |
| News | ? | ? | ? | ? |

### Layer Pattern Consistency

| Dataset | Strongest Layer | Avg Max Activation | Selectivity (%) |
|---------|----------------|-------------------|-----------------|
| Shakespeare | 1 | 81.2 | 0.85% |
| Python | ? | ? | ? |
| Wikipedia | ? | ? | ? |
| News | ? | ? | ? |

---

## 📝 Implementation Plan

### Step 1: Prepare Alternative Datasets

**Python Code Dataset** (Priority 1):
```bash
# Collect Python files from GitHub
# Target: 1-2MB total, diverse repos
# Clean: Remove comments, standardize formatting
# Save: training-datasets/python_code/train.txt
```

**Preprocessing**:
- Byte-level encoding (same as Shakespeare)
- Train/val split (90/10)
- Size matching (~1.1MB)

### Step 2: Training Script (Reusable)

**Modify `train_instrumented.py`**:
```python
# Add dataset selection
DATASET = "shakespeare"  # or "python", "wikipedia", etc.

def get_data_path():
    datasets = {
        'shakespeare': 'training-datasets/shakespeare/input.txt',
        'python': 'training-datasets/python_code/train.txt',
        'wikipedia': 'training-datasets/wikipedia/train.txt',
    }
    return datasets[DATASET]
```

**Run Training**:
```bash
# Shakespeare (baseline - already done)
python train_instrumented.py --dataset shakespeare --output results_shakespeare/

# Python code
python train_instrumented.py --dataset python --output results_python/

# Wikipedia
python train_instrumented.py --dataset wikipedia --output results_wikipedia/
```

### Step 3: Automated Analysis Pipeline

**Create `analyze_dataset_run.sh`**:
```bash
#!/bin/bash
DATASET=$1  # e.g., "python"
RESULTS_DIR="results_${DATASET}"

# 1. Layer analysis
python experiments/1_analyze_hebbian_patterns.py \
    --results-dir $RESULTS_DIR \
    --output experiments/${DATASET}_layers.json

# 2. Pattern decoding
python experiments/2_decode_layer1_patterns.py \
    --results-dir $RESULTS_DIR \
    --output experiments/${DATASET}_patterns.json

# 3. Bayesian surprise
python experiments/5_bayesian_surprise_correlation.py \
    --results-dir $RESULTS_DIR \
    --output experiments/${DATASET}_surprise.json

echo "Analysis complete for $DATASET"
```

### Step 4: Cross-Dataset Comparison

**Create `compare_datasets.py`**:
```python
"""
Compare neuron emergence across datasets

Generates:
- Neuron identity comparison
- Surprise correlation comparison
- Layer consistency analysis
"""

import json
from pathlib import Path

datasets = ['shakespeare', 'python', 'wikipedia']

results = {}
for dataset in datasets:
    # Load pattern analysis
    patterns = json.load(open(f"experiments/{dataset}_patterns.json"))

    # Load surprise analysis
    surprise = json.load(open(f"experiments/{dataset}_surprise.json"))

    results[dataset] = {
        'dominant_neuron': patterns['dominant_neuron'],
        'layer': patterns['layer'],
        'head': patterns['head'],
        'fire_loss': surprise['fire_vs_nofire']['fire_mean_loss'],
        'nofire_loss': surprise['fire_vs_nofire']['nofire_mean_loss'],
        'loss_ratio': surprise['fire_vs_nofire']['loss_ratio'],
        'p_value': surprise['fire_vs_nofire']['t_p_value'],
    }

# Generate comparison report
print("Cross-Dataset Neuron Emergence Analysis")
print("="*80)
# ... detailed comparison
```

---

## ⏱️ Time Estimate

### Minimal Version (Python Code Only)

**Day 3**:
- Morning: Collect and prepare Python dataset (2-3 hours)
- Afternoon: Train BDH on Python (30 min), run analysis pipeline (1 hour)
- Evening: Compare results, generate report (1 hour)
- **Total**: ~5 hours

**Expected Output**: Clear answer on whether neuron/pattern generalizes

### Full Version (3 Datasets)

**Week 1** (Days 3-5):
- Day 3: Python code
- Day 4: Wikipedia
- Day 5: News articles + cross-dataset comparison
- **Total**: ~15 hours across 3 days

---

## 🎯 Decision Criteria

### Evidence for Generalization (H1)

**Strong Evidence**:
- Same neuron ID (±100) across datasets
- Same layer (Layer 1) and head (Head 2)
- Bayesian surprise correlation (ratio >1.2, p<0.001) in all datasets

**Moderate Evidence**:
- Different neuron IDs, but same layer/head pattern
- Surprise correlation present but weaker
- 2 out of 3 datasets show pattern

### Evidence for Specificity (H2)

**Strong Evidence**:
- Different neurons across datasets (e.g., neuron 1763 for Shakespeare, 5422 for Python)
- Different layers (e.g., Layer 1 for prose, Layer 3 for code)
- Surprise correlation only in some datasets

---

## 📊 Expected Outcomes

### Scenario A: Universal Pattern (Best Case)

**Finding**: Same layer/head, similar neuron range
**Implication**: Hebbian learning universally discovers information boundaries
**Paper Impact**: Strong - fundamental discovery
**Integration**: Single storage trigger works across domains

### Scenario B: Partial Generalization (Likely)

**Finding**: Same layer, different neurons per domain
**Implication**: Architecture guides emergence, but domain matters
**Paper Impact**: Moderate - domain-specific triggers, universal principle
**Integration**: Need domain detection → route to appropriate neuron

### Scenario C: No Generalization (Null)

**Finding**: Random neurons, no consistent pattern
**Implication**: Shakespeare result was spurious or architecture-specific
**Paper Impact**: Low - interesting observation, not generalizable
**Integration**: Re-think storage trigger strategy

---

## 🚀 Immediate Next Step

**Recommendation**: **Run Python code experiment immediately**

**Why Python First**:
1. **Maximum contrast**: Code vs prose = strongest test
2. **Fast to collect**: GitHub has abundant Python code
3. **Clear boundaries**: Function/class definitions are unambiguous
4. **Single experiment**: Answers the core question

**If Python shows similar pattern → Strong evidence for generalization**
**If Python differs → Need to understand why (syntax? structure?)**

---

## 📝 Implementation Commands

### Quick Start (Python Dataset)

```bash
# 1. Collect Python code
cd /home/todd/olympus/models/BDH
mkdir -p training-datasets/python_code

# Simple approach: Use existing Python files
find /usr/lib/python3.12 -name "*.py" -type f | \
    head -100 | \
    xargs cat > training-datasets/python_code/collected.py

# Clean and trim to ~1MB
head -c 1100000 training-datasets/python_code/collected.py > \
    training-datasets/python_code/train.txt

# 2. Run training
python train_instrumented.py  # (with dataset='python')

# 3. Run analysis pipeline
bash analyze_dataset_run.sh python

# 4. Compare results
python compare_datasets.py
```

---

## 🔬 Alternative: Quick Probe (30 minutes)

**Skip full training**, test on pretrained models:

If we have access to other trained BDH models:
1. Load checkpoint
2. Run Experiments 2 & 5 (pattern + surprise)
3. Compare neuron IDs

This gives quick answer without 30-minute training.

---

## 📈 Success Metrics

**Minimum Viable Result**:
- 1 alternative dataset (Python)
- Neuron identity comparison
- Bayesian surprise test
- Clear conclusion on generalization

**Full Result**:
- 3 alternative datasets
- Cross-dataset statistical analysis
- Neuron topology visualization
- Published comparison table

---

**Status**: Planning complete
**Next Action**: Collect Python dataset and run training
**Expected Completion**: End of Day 3
**Decision Point**: If Python generalizes, proceed with memory integration; if not, investigate further

---

## 🎓 Scientific Rigor

**Why This Matters**:
- Prevents overfitting conclusions to single dataset
- Tests **lottery ticket hypothesis** (same ticket wins across datasets?)
- Validates **universal vs domain-specific** boundary detection
- Essential for peer review and publication

**User's Intuition**: ✅ Correct - we need this control before making strong claims

---

**Next Step**: Approve Python dataset experiment, and I'll start collecting data and running the training pipeline.
