# Hypothesis: Iterative Refinement via Failed Problem Re-training

**Date:** 2025-11-01
**Experiment Series:** Multi-Domain Reasoning Engine
**Phase:** Post-Fine-Tuning Iterative Improvement

---

## Core Hypothesis

**Two-stage learning creates network structure (backprop) and activation patterns (reward modulation), but quality of learning can be measured and improved through iterative refinement on failed problems.**

### The Learning Quality Question

If backpropagation builds the network topology and reward modulation strengthens successful activation patterns ("muscle memory"), then:

1. **Failed problems reveal gaps** in the network structure or weak activation patterns
2. **Targeted retraining** on failed problems should strengthen those specific pathways
3. **Iterative cycles** should show diminishing returns (convergence to capability limit)
4. **Cross-domain patterns** in failures may reveal fundamental reasoning gaps vs. domain-specific weaknesses

---

## Theoretical Foundation

### Geometric Semantic Space

**Meaning exists as geometric relationships between points in vector space.**

- **Strong pathways**: High activation → successful pattern completion
- **Weak pathways**: Low activation → failed pattern completion
- **Failed problems**: Indicators of weak geometric relationships

### Layer Specialization

Different domains activate different layers (Shakespeare: Layer 1 for ".\n" primitive).

**Questions:**
- Do failed problems correlate with specific layer weaknesses?
- Do certain layers need strengthening more than others per domain?
- Can we visualize "capability gaps" as geometric holes in semantic space?

---

## Experimental Design

### Experiment 1: Problem-Level Tracking (Current Missing Piece)

**Objective:** Track individual problem success/failure during fine-tuning

**Method:**
1. Parse test data into discrete problems using delimiters:
   - MATH: `=== Problem {ID} ===` ... `=== End ===`
   - GSM8K: Similar structure
   - ARC: Grid-based problems
   - Code: Function definitions
   - Logic: Argument structures

2. Evaluate each problem as a unit:
   - Calculate per-problem accuracy (not just per-token)
   - Define success threshold (e.g., >80% token accuracy)
   - Track problem ID, success/failure, accuracy score

3. Track layer activations per problem:
   - Which layers activate during this problem?
   - Correlation between layer activation strength and success?

**Output:**
```json
{
  "MATH": {
    "total_problems": 2000,
    "baseline_success": 1460,
    "baseline_failed": [654, 567, 2126, 900, ...],
    "finetuned_success": 1650,
    "finetuned_failed": [654, 900, ...],  # Reduced set
    "improvement": "+190 problems (+9.5%)",
    "persistent_failures": [654, 900, ...],  # Still failed after fine-tuning
    "newly_fixed": [567, 2126, ...],  # Fixed by fine-tuning
    "newly_broken": [...]  # Succeeded baseline, failed after fine-tuning
  }
}
```

**Key Metrics:**
- Success rate per domain (baseline vs. fine-tuned)
- Persistent failure rate (problems that never succeed)
- Fix rate (% of failed problems fixed by fine-tuning)
- Regression rate (newly broken problems - should be near 0)

---

### Experiment 2: Targeted Retraining on Failed Problems

**Objective:** Test if targeted retraining improves persistent failures

**Hypothesis:** Training specifically on failed problems will strengthen weak activation patterns and improve success rate more efficiently than broad retraining.

**Method:**

**Phase A: Baseline + Fine-tune (DONE in current run)**
1. Train on balanced multi-domain dataset
2. Fine-tune with reward modulation
3. Identify persistent failures per domain

**Phase B: Targeted Refinement (NEW)**
1. **Load fine-tuned model** (`checkpoint_after_{domain}.pt`)
2. **Create failure dataset** from persistent failures only
3. **Retrain with higher reward emphasis** on these problems:
   - Increase reward scale: `0.2 + 0.8 * accuracy` (more aggressive)
   - Higher learning rate: `2e-4` (faster adaptation)
   - Multiple passes: 3-5 epochs on failure set
4. **Re-evaluate** on full test set
5. **Track metrics:**
   - Persistent failure improvement
   - Overall domain accuracy change
   - Layer activation changes

**Phase C: Iterative Cycles**
1. Repeat Phase B on remaining failures
2. Track diminishing returns:
   - Cycle 1: Fix X% of failures
   - Cycle 2: Fix Y% of remaining (expect Y < X)
   - Cycle 3: Fix Z% (expect Z < Y)
3. **Convergence**: When improvement < 1%, stop (capability limit reached)

**Output Per Cycle:**
```json
{
  "cycle": 1,
  "domain": "MATH",
  "starting_failures": 350,
  "ending_failures": 280,
  "fixed": 70,
  "improvement_rate": 0.20,
  "overall_accuracy": 0.86,
  "dominant_layer_changes": {
    "before": "L3",
    "after": "L2"  # Did refinement shift specialization?
  }
}
```

---

### Experiment 3: Cross-Domain Failure Analysis

**Objective:** Identify if failures cluster around specific reasoning patterns

**Hypothesis:** Failed problems across domains may share common reasoning primitives (e.g., multi-step logic, symbolic manipulation, spatial reasoning).

**Method:**
1. **Categorize failures** by reasoning type:
   - **Symbolic manipulation** (algebra, code syntax)
   - **Multi-step reasoning** (logic chains, proofs)
   - **Spatial reasoning** (ARC grids, geometry)
   - **Contextual understanding** (narrative, nuance)

2. **Cluster analysis**:
   - Do MATH failures correlate with MBPP failures?
   - Do Logic failures predict LSAT failures?
   - Are there "universal hard problems" that fail across domains?

3. **Layer correlation**:
   - Do failures in domain X correlate with weak activation in specific layers?
   - Do successful domains share layer activation patterns?

**Outcome:**
- Identify fundamental reasoning gaps vs. domain-specific weaknesses
- Guide future architecture improvements (e.g., "add layer for spatial reasoning")

---

## Expected Outcomes

### If Hypothesis is Correct:

1. **Problem-level tracking** will reveal:
   - ~10% of problems account for most failures
   - Persistent failures cluster by reasoning type
   - Layer activation correlates with success/failure

2. **Targeted retraining** will show:
   - 20-30% improvement on persistent failures (Cycle 1)
   - 10-15% improvement (Cycle 2)
   - <5% improvement (Cycle 3+) → convergence
   - Overall domain accuracy: +5-8% boost

3. **Iterative refinement** will demonstrate:
   - Diminishing returns (convergence curve)
   - Capability ceiling emerges (some problems never succeed)
   - Layer specialization stabilizes (no more dominance shifts)

### If Hypothesis is Wrong:

1. **Targeted retraining shows no improvement**
   - → Network lacks capacity (too small)
   - → Failures are random, not systematic
   - → Reward modulation doesn't strengthen pathways

2. **Improvements are temporary**
   - → Catastrophic forgetting (retraining breaks other problems)
   - → Overfitting to failure set

3. **No clustering in failures**
   - → Failures are noise, not systematic gaps
   - → Each problem is independent (no shared reasoning primitives)

---

## Research Questions

### Quality of Learning

1. **What percentage of problems are "learnable" with current architecture?**
   - Convergence point tells us capacity limit

2. **Do failed problems share common features?**
   - Reasoning type, length, complexity, domain-specific vs. universal

3. **Does targeted retraining improve or degrade overall performance?**
   - Risk: Overfitting to failures, breaking previously correct problems

### Layer Specialization

1. **Do different problem types activate different layers?**
   - Symbolic: L1-L2
   - Multi-step: L3-L4
   - Contextual: L5-L6

2. **Do failures correlate with weak layer activation?**
   - Failed problems → lower max activation in dominant layer?

3. **Does targeted retraining shift layer dominance?**
   - Refinement cycles change which layers specialize?

### Geometric Semantics

1. **Can we visualize "holes" in the semantic space?**
   - Failed problems cluster geometrically?
   - PCA on embeddings of failed vs. successful problems

2. **Does reward modulation "fill in" semantic gaps?**
   - Embedding space becomes more dense after refinement?

---

## Implementation Plan

### Script: `finetune_with_tracking.py`

**Phase 1: Baseline + Fine-tune + Track**
- Load trained model
- Baseline evaluation: track per-problem success/failure
- Fine-tune with rewards: track improvements per problem
- Output: `failed_problems_{domain}.json`

### Script: `targeted_refinement.py`

**Phase 2: Iterative Refinement**
- Load fine-tuned model
- Load failed problems list
- Create targeted dataset from failures only
- Retrain with higher reward emphasis
- Re-evaluate on full test set
- Output: `refinement_cycle_{N}_results.json`

### Script: `analyze_failure_patterns.py`

**Phase 3: Failure Analysis**
- Cluster failures by reasoning type
- Cross-domain correlation analysis
- Layer activation heatmaps for successful vs. failed
- Embedding space visualization
- Output: `failure_analysis_report.md` + visualizations

---

## Success Metrics

### Quantitative

1. **Problem fix rate per cycle**
   - Cycle 1: >20% of failures fixed
   - Convergence: <1% improvement

2. **Overall accuracy improvement**
   - Target: +5-8% over baseline fine-tuning

3. **Regression rate**
   - <1% of previously successful problems break

### Qualitative

1. **Failure clustering**
   - Clear patterns emerge (reasoning types)
   - Cross-domain correlations exist

2. **Layer specialization stability**
   - Dominant layers per domain stabilize after refinement

3. **Semantic space density**
   - Embeddings show reduced gaps/holes

---

## Relation to Previous Work

### Shakespeare Experiment

**Finding:** Layer 1 dominated because ".\n" primitive was foundational.

**Question for this experiment:**
- Do failed problems lack foundational primitives?
- Are certain layers underutilized, indicating missing building blocks?

### MATH Competition (Previous Results)

**Finding:** 10% improvement with reward modulation (76% → 84%).

**Question for this experiment:**
- What was the persistent failure rate?
- Could targeted retraining push to 90%+?
- Was there a capability ceiling?

---

## Future Directions

### If Successful:

1. **Automated curriculum learning**
   - Identify weak reasoning types
   - Generate synthetic problems for those types
   - Iterative refinement loop

2. **Architecture improvements**
   - Add specialized layers for weak reasoning types
   - Increase capacity in bottleneck layers

3. **Multi-model ensemble**
   - Train specialists per reasoning type
   - Route problems to appropriate specialist

### If Unsuccessful:

1. **Increase model size**
   - Current architecture may lack capacity
   - Scale to 100M+ parameters

2. **Different reward functions**
   - Current: Linear scaling by accuracy
   - Alternative: Binary rewards, curriculum-based, uncertainty-based

3. **Hybrid approaches**
   - Combine backprop, reward modulation, and meta-learning
   - Explicit memory for failure cases

---

## Conclusion

**This experiment tests whether machine learning quality can be iteratively improved through targeted refinement based on failure analysis.**

The hypothesis rests on two key assumptions:

1. **Failures are systematic**, not random (reveal capability gaps)
2. **Targeted retraining strengthens weak pathways** without breaking strong ones

**Success** would demonstrate that machines can "practice" their weak areas, analogous to human learning.

**Failure** would indicate either:
- Insufficient capacity (architecture too small)
- Failures are noise (no systematic patterns)
- Catastrophic forgetting (refinement breaks existing knowledge)

Either outcome advances our understanding of how neural networks learn and where their limits lie.

---

## Next Steps

1. **Let current fine-tuning run complete** → Get baseline improvement metrics
2. **Implement problem-level tracking** → Identify persistent failures
3. **Run targeted refinement cycles** → Test iterative improvement hypothesis
4. **Analyze failure patterns** → Find systematic gaps in reasoning
5. **Iterate or conclude** → Either refine further or hit capability ceiling

**Files to Create:**
- `finetune_with_tracking.py` (enhanced version with per-problem metrics)
- `targeted_refinement.py` (iterative cycle on failed problems)
- `analyze_failure_patterns.py` (clustering and visualization)

**Expected Timeline:**
- Current run: ~2-3 hours (in progress)
- Problem tracking run: ~3-4 hours
- Refinement cycles: ~2 hours per cycle × 3 cycles = ~6 hours
- Analysis: ~1 hour

**Total:** ~12-15 hours of compute time to answer the iterative refinement hypothesis.
