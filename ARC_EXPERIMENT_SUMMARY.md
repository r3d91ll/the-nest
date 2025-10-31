# ARC Dataset Generalization Experiment

**Date**: October 31, 2025 (Day 2 Evening)
**Status**: Training in progress
**Goal**: Test whether Neuron 1763 pattern generalizes beyond Shakespeare

---

## 🎯 Research Question

**Does the same neuron (or pattern) emerge for abstract reasoning tasks (ARC) as for prose (Shakespeare)?**

This is the critical control experiment to validate our Bayesian surprise discovery.

---

## 📊 Experimental Setup

### Dataset Comparison

| Aspect | Shakespeare | ARC |
|--------|-------------|-----|
| **Domain** | Literary prose | Abstract reasoning puzzles |
| **Structure** | Dialogue, verse, scenes | Input/output grids, task descriptions |
| **Size** | 1.1MB | 741KB (train) + 1.1MB (val) |
| **Boundaries** | Scene breaks, dialogue turns | Task boundaries, example separators |
| **Content** | Natural language | Numbers (0-9), grid patterns |
| **Syntax** | Shakespearean English | Structured text + grids |

### Why ARC is the Perfect Test

1. **Maximum Contrast**: Grids vs prose → fundamentally different patterns
2. **Clear Boundaries**: Task separators are explicit (`=== TASK ... ===`)
3. **Reasoning-Focused**: Tests if boundary detection works for logical structures
4. **Bayesian Surprise**: Grid transformations should have clear surprise signals

---

## 🔬 Hypotheses

### H1: Universal Boundary Detection (Strongest Claim)

**Prediction**:
- Same neuron (1763 ± 100) emerges in Layer 1, Head 2
- Fires at task boundaries (`=== TASK ... ===`)
- Correlates with Bayesian surprise (ratio >1.2, p<0.001)

**If True**: Hebbian learning universally discovers information-theoretic boundaries

### H2: Layer/Head Consistency (Moderate Claim)

**Prediction**:
- Different neuron ID, but same Layer 1, Head 2 pattern
- Dominant neuron handles 50-70% of strong activations
- Still correlates with surprise

**If True**: Architecture guides emergence, neuron ID varies per domain

### H3: Domain-Specific (Weaker Claim)

**Prediction**:
- Different layer or head emerges
- Still has a dominant neuron, but different location
- May or may not correlate with surprise

**If True**: Domain matters more than we thought

### H0: No Pattern (Null)

**Prediction**:
- No clear dominant neuron
- No surprise correlation
- Random distribution

**If True**: Shakespeare result was spurious

---

## 📈 What We're Measuring

### Training Progress (Every 200 Steps)

| Checkpoint | Metrics Saved |
|-----------|---------------|
| 200, 400, 600, 800, 1000 | Model, synapses, sparsity stats |

### Analysis Pipeline (After Training)

1. **Layer Analysis** (Experiment 1 equivalent)
   - Which layer has strongest Hebbian activations?
   - Expected: Layer 1 (if generalizes)

2. **Pattern Decoding** (Experiment 2 equivalent)
   - Which neurons dominate?
   - Expected: One dominant neuron with 50-70% share

3. **Neuron Deep Dive** (Experiment 3 equivalent)
   - Evolution during training
   - Fire vs no-fire contexts

4. **Bayesian Surprise** (Experiment 5 equivalent)
   - Correlation with per-token loss
   - Fire vs no-fire loss ratio
   - Expected: ratio >1.2, p<0.001

---

## 🎲 Expected Outcomes

### Best Case (H1 Confirmed)

```
Shakespeare Results:
  Dominant Neuron: 1763 (Layer 1, Head 2)
  Strong Acts %:   65.5%
  Fire/No-fire:    1.26x loss ratio (p < 1e-22)

ARC Results:
  Dominant Neuron: 1763 ± 100 (Layer 1, Head 2)
  Strong Acts %:   60-70%
  Fire/No-fire:    1.2-1.3x loss ratio (p < 0.001)
```

**Conclusion**: Universal boundary detector confirmed!

### Likely Case (H2 Confirmed)

```
Shakespeare Results:
  Dominant Neuron: 1763 (Layer 1, Head 2)

ARC Results:
  Dominant Neuron: 3421 (Layer 1, Head 2)  ← Different ID
  Strong Acts %:   55-65%
  Fire/No-fire:    1.15-1.25x loss ratio (p < 0.01)
```

**Conclusion**: Layer/head pattern generalizes, neuron ID is dataset-specific

### Weak Case (H3 Confirmed)

```
ARC Results:
  Dominant Neuron: 5204 (Layer 3, Head 1)  ← Different location
  Strong Acts %:   40-50%
  Fire/No-fire:    1.05-1.15x loss ratio
```

**Conclusion**: Domain-specific patterns, weaker evidence

### Null Case (H0)

```
ARC Results:
  No dominant neuron
  Activations distributed evenly
  No surprise correlation
```

**Conclusion**: Shakespeare result was spurious or architecture-specific

---

## 📁 Files Generated

### Training Output

- `results_arc/final_model.pt` - Trained ARC model
- `results_arc/final_synapses.npz` - Synapse matrices
- `results_arc/checkpoint_{200,400,600,800}/` - Training evolution

### Analysis Output

- `experiments/arc_layers.json` - Layer analysis
- `experiments/arc_patterns.json` - Pattern decoding
- `experiments/arc_neuron_1763.json` - Dominant neuron analysis
- `experiments/arc_surprise.json` - Bayesian surprise correlation

### Comparison

- `experiments/DATASET_COMPARISON.md` - Shakespeare vs ARC
- `experiments/dataset_comparison.png` - Side-by-side visualization

---

## ⏱️ Timeline

**Training**: ~30 minutes (1000 iterations, same as Shakespeare)

**Analysis**: ~1 hour
- Layer analysis: 10 min
- Pattern decoding: 15 min
- Neuron deep dive: 20 min
- Bayesian surprise: 15 min

**Comparison**: ~30 minutes
- Generate comparison report
- Create visualizations
- Draw conclusions

**Total**: ~2 hours from start to conclusion

---

## 🎯 Decision Criteria

### Proceed with Memory Integration

**Requirements** (at least 2 of 3):
1. ✅ Same layer (Layer 1) across datasets
2. ✅ Dominant neuron pattern (50%+ share)
3. ✅ Bayesian surprise correlation (p < 0.01)

**If met**: Strong evidence for generalization → Proceed with storage prototype

### Need More Data

**If only 1 of 3**:
- Test third dataset (e.g., Python code, Wikipedia)
- Investigate why generalization is partial

### Reconsider Approach

**If 0 of 3**:
- Shakespeare result may be spurious
- Re-think storage trigger strategy
- Consider alternative architectures

---

## 💡 Key Insights Expected

### If H1 (Universal Pattern)

**Paper Title**: *"Universal Bayesian Surprise Detection via Hebbian Learning: Information-Theoretic Boundaries Emerge Across Domains"*

**Key Claims**:
- Hebbian learning discovers optimal storage positions universally
- Single neuron (Layer 1, Head 2) detects information boundaries
- Works for prose, abstract reasoning, and (likely) code

**Impact**: **Major** - fundamental discovery in biological deep learning

### If H2 (Layer/Head Consistency)

**Paper Title**: *"Architectural Inductive Biases for Boundary Detection: Layer 1 as Universal Segmentation Layer"*

**Key Claims**:
- Layer 1 architecture guides boundary detection
- Neuron IDs vary, but pattern consistent
- Domain-specific triggers with universal principle

**Impact**: **Moderate-High** - architectural insight + domain adaptation

### If H3 (Domain-Specific)

**Paper Title**: *"Domain-Specific Boundary Detectors in Hebbian Networks"*

**Key Claims**:
- Different domains require different triggers
- Hebbian learning adapts to structure
- Need domain detection for memory integration

**Impact**: **Moderate** - practical insight, engineering contribution

---

## 🔬 Scientific Rigor

**Why This Experiment Matters**:

1. **Replication**: Tests if Shakespeare result is reproducible
2. **Generalization**: Tests if principle extends beyond prose
3. **Falsifiability**: Clear criteria for accepting/rejecting hypotheses
4. **Publication**: Essential control for peer review

**User's Insight**: ✅ Correct - we need this before making strong claims

---

## 🚀 What Happens Next

### If Successful (H1 or H2)

1. **Day 3**: Complete ARC analysis and comparison
2. **Week 2**: Proceed with memory integration
   - Use Layer 1, Head 2 as universal trigger
   - Adapt threshold per domain if needed
3. **Week 3**: Test on longer sequences, multiple domains
4. **Week 4**: Paper draft + publication prep

### If Inconclusive (H3)

1. **Day 3-4**: Test third dataset (Python code or Wikipedia)
2. **Day 5**: Analyze pattern across 3 datasets
3. **Week 2**: Design domain-adaptive triggers
4. **Week 3-4**: Multi-domain memory system

### If Null (H0)

1. **Day 3**: Deep dive into why Shakespeare worked but ARC didn't
2. **Day 4**: Alternative hypotheses (architecture, dataset size, etc.)
3. **Week 2**: Re-design storage trigger strategy
4. **Week 3-4**: Test new approach

---

## 📊 Comparison Table (To Be Filled)

| Metric | Shakespeare | ARC | Generalization? |
|--------|-------------|-----|-----------------|
| **Dominant Layer** | 1 | ? | ? |
| **Dominant Head** | 2 | ? | ? |
| **Dominant Neuron** | 1763 | ? | ? |
| **Strong Acts %** | 65.5% | ? | ? |
| **Fire Loss** | 2.81 | ? | ? |
| **No-Fire Loss** | 2.23 | ? | ? |
| **Loss Ratio** | 1.26x | ? | ? |
| **p-value** | 1.73e-22 | ? | ? |
| **Bayesian Surprise?** | ✅ Yes | ? | ? |

---

**Status**: Training in progress (~30 min remaining)

**Next**: Run analysis pipeline on trained ARC model

**Expected**: Results by end of Day 2 / beginning of Day 3

**Decision Point**: Proceed with memory integration or test more datasets?

---

**This is the critical experiment** - results will determine whether we have a fundamental discovery or a domain-specific observation.
