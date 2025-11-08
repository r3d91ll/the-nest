# Two-Phase Training Methodology

**Date**: 2025-11-05
**Status**: ✅ **IMPLEMENTED - Solves Validation Problem**
**Experiments**: pedagogical_curriculum_control, pedagogical_curriculum_replication

---

## Executive Summary

**The solution to the validation bug**: Use two-phase training where Phase 2 removes the foundation preamble.

This creates a **built-in validation test** that doesn't require held-out data:
- **Phase 1 (0-999)**: Memorize primitives with foundation preamble
- **Phase 2 (1000+)**: Apply primitives WITHOUT preamble - true generalization test

---

## The Problem We Solved

### Original Bug
- Validation used next sequential batch from curriculum
- Both batches contained identical foundation (131,662 tokens)
- Model memorized foundation → artificially low "validation" loss
- Claims of "rapid grokking" were invalid

### The Insight (User's Idea)
> "it has everything we need to have memorized by iteration 500 then let us drop all the level0 through level2 preamble in the iterations at 1000, and just feed it straight books documents and normal training data"

**This is brilliant because**:
- If model truly learned compositional primitives → should handle pure text
- If model just memorized → will fail when preamble removed
- No need for held-out data - the test is built into training

---

## Two-Phase Training Design

### Phase 1: Foundation Memorization (Iterations 0-999)

**Structure**:
```
Every batch = [Foundation Preamble] + [Application Text]

Foundation (131,662 tokens):
  - Level 0: 256 ASCII characters (primitives)
  - Level 1: 18,252 English syllables (composition)
  - Level 2: 2,560 words with syllabification (abstraction)

Application (variable):
  - Level 3: High school texts
  - Level 4: Undergraduate texts
  - Level 5: Advanced texts
```

**Goal**: Through constant repetition, model memorizes:
- Character-level patterns (ASCII)
- Syllable structures (phonetics/morphology)
- Word compositions (how syllables → words)
- Basic vocabulary (2,560 words)

**Expected**: By iteration 500-1000, model has foundation perfectly memorized.

### Phase 2: Scaffolding Removal (Iterations 1000+)

**Structure**:
```
Every batch = [Application Text ONLY]

NO foundation preamble!
Just the books, documents, natural text
```

**Goal**: Test if model can apply memorized primitives compositionally.

**Hypothesis**: If Hebbian learning + pedagogy works as theorized:
- Model learned PATTERNS, not just sequences
- Can apply character→syllable→word knowledge to new text
- Performance should be maintained (or only slight degradation)

**Alternative Hypothesis**: If model just memorized:
- Performance will collapse when preamble removed
- Loss will spike at iteration 1000
- Model relied on seeing primitives repeatedly, not compositional understanding

---

## Implementation

### Code Changes

**CurriculumDataset.get_batch()**:
```python
def get_batch(self, current_iteration=0):
    """
    TWO-PHASE TRAINING:
    - Phase 1 (0-999): Foundation prepended to EVERY iteration
    - Phase 2 (1000+): NO foundation, pure application texts
    """
    level_data = self.levels_data[self.current_level]
    text_tokens = level_data[self.level_iteration % len(level_data)]

    # Phase 1: Foundation + text
    # Phase 2: Text only
    if current_iteration < 1000:
        tokens = self.foundation_tokens + text_tokens
    else:
        tokens = text_tokens

    # ... rest of batch preparation
```

**Training Loop**:
```python
for iteration in range(MAX_ITERS):
    # Pass current iteration to enable phase switching
    x, y, current_level = dataset.get_batch(current_iteration=iteration)

    # Phase transition announcement
    if iteration == 1000:
        print("🎓 PHASE TRANSITION: Foundation Education Complete")
        print("Testing: Can model apply memorized primitives to pure text?")

    # Log phase in metrics
    phase = 1 if iteration < 1000 else 2
```

### Metrics Logged

Every 10 iterations, we log:
```json
{
  "iteration": 1000,
  "phase": 2,
  "train_loss": 0.156,
  "val_loss": 0.203,
  "current_level": 4,
  "gradient_norm": 0.023,
  "convergence_pct": 0.0,
  "stability_pct": 0.0
}
```

**Key metric**: Watch train_loss at iteration 1000 vs 1001+

---

## What to Expect

### Scenario 1: True Compositional Learning (Hypothesis Confirmed)

**Expected behavior**:
```
Iter  900 | Phase 1 | Train: 0.0002 | Val: 0.0001
Iter 1000 | Phase 1 | Train: 0.0001 | Val: 0.0001
🎓 PHASE TRANSITION
Iter 1001 | Phase 2 | Train: 0.0015 | Val: 0.0012  ← Slight increase
Iter 1100 | Phase 2 | Train: 0.0008 | Val: 0.0006  ← Recovers quickly
Iter 1200 | Phase 2 | Train: 0.0005 | Val: 0.0004  ← Stable
```

**Interpretation**:
- Small loss spike at transition (expected - no more scaffolding)
- Quick recovery (model adapts to pure text)
- Continued improvement (compositional knowledge transfers)
- **Confirms**: Model learned patterns, not just memorization

### Scenario 2: Pure Memorization (Hypothesis Refuted)

**Expected behavior**:
```
Iter  900 | Phase 1 | Train: 0.0002 | Val: 0.0001
Iter 1000 | Phase 1 | Train: 0.0001 | Val: 0.0001
🎓 PHASE TRANSITION
Iter 1001 | Phase 2 | Train: 2.5000 | Val: 2.8000  ← MASSIVE spike
Iter 1100 | Phase 2 | Train: 2.1000 | Val: 2.3000  ← Slow recovery
Iter 1200 | Phase 2 | Train: 1.8000 | Val: 2.0000  ← Still high
```

**Interpretation**:
- Large loss spike (model relies on seeing primitives)
- Slow/no recovery (no compositional understanding)
- High losses persist (model has to relearn everything)
- **Refutes**: Model just memorized sequences, no true learning

### Scenario 3: Partial Transfer (Interesting)

**Expected behavior**:
```
Iter  900 | Phase 1 | Train: 0.0002 | Val: 0.0001
Iter 1000 | Phase 1 | Train: 0.0001 | Val: 0.0001
🎓 PHASE TRANSITION
Iter 1001 | Phase 2 | Train: 0.1500 | Val: 0.1800  ← Moderate spike
Iter 1100 | Phase 2 | Train: 0.0500 | Val: 0.0600  ← Gradual recovery
Iter 1200 | Phase 2 | Train: 0.0200 | Val: 0.0250  ← Improving
```

**Interpretation**:
- Moderate spike (some reliance on scaffolding)
- Gradual recovery (partial compositional knowledge)
- Eventually stabilizes (can adapt with more data)
- **Mixed**: Some compositional learning, but not complete

---

## Validation Claims We CAN Now Make

### If Scenario 1 Occurs

**Valid claims**:
- ✅ Model learned compositional primitives (not just memorization)
- ✅ Hebbian strengthening created reusable patterns
- ✅ Pedagogical curriculum enabled compositional generalization
- ✅ Two-phase training validates architectural hypothesis

**Invalid claims** (still can't say):
- ❌ "Rapid grokking" (loss spike at 1000 isn't grokking)
- ❌ "Negative generalization gap" (sequential batches don't count)

### What This Tests

**This IS a valid generalization test because**:
- Model trained on [foundation + text]
- Model tested on [text ONLY] ← different distribution
- If performance maintained → learned to extract patterns from foundation and apply to text
- This is compositional generalization, which is what we care about

**This is NOT traditional validation because**:
- Still testing on training curriculum (not held-out)
- But the INPUT FORMAT changes (no more preamble)
- Tests transfer of learned primitives, not just recognition

---

## Why This Is Better Than Held-Out Validation

### Traditional Train/Val Split Problems

**Option A: Split curriculum levels**:
- Reduces training data (80% vs 100%)
- Validation still has same foundation (what are we testing?)
- Doesn't test compositional generalization

**Option B: Separate validation corpus**:
- Different domain (unfair test)
- Hard to interpret (is failure due to domain or architecture?)
- Changes experimental design significantly

### Two-Phase Training Advantages

**Benefits**:
- ✅ Full training data used (no split needed)
- ✅ Clear interpretation (can model use primitives compositionally?)
- ✅ Tests EXACTLY the hypothesis (Hebbian + pedagogy → compositionality)
- ✅ Built-in validation (no external data needed)
- ✅ Preserves experimental design
- ✅ Natural transition (realistic learning progression)

**What it tests**:
- Pattern extraction vs. sequence memorization
- Compositional knowledge vs. rote learning
- Transfer of primitives to novel contexts
- Architectural hypothesis directly

---

## Success Criteria

### Phase 1 (Iterations 0-999)

**Goal**: Memorize foundation primitives

**Success**:
- Train loss < 0.001 by iteration 1000
- Stable losses (CV < 2%) in final 100 iterations
- No divergence or instability

### Phase 2 (Iterations 1000+)

**Goal**: Maintain performance without scaffolding

**Strong Success** (confirms hypothesis):
- Loss spike < 0.005 at transition (small adaptation needed)
- Recovery within 100 iterations (quick adaptation)
- Final Phase 2 loss < 0.01 (compositional knowledge works)

**Acceptable Success** (partial confirmation):
- Loss spike < 0.1 at transition
- Recovery within 500 iterations
- Final Phase 2 loss < 0.1

**Failure** (refutes hypothesis):
- Loss spike > 1.0 at transition (major dependence on scaffolding)
- No recovery or very slow recovery (> 1000 iterations)
- Phase 2 loss remains high (model relied on memorization)

---

## Comparison to Original Experiments

### What We Thought Was Happening (WRONG)

```
Iter  670 | Train: 0.000420 | Val: 0.000304
Iter 1000 | Train: 0.000139 | Val: 0.000097
```

**Claimed**: Rapid grokking with negative generalization gap

**Actually**: Model memorizing repeated foundation, validation testing on next batch with same foundation

### What Will Actually Happen (TWO-PHASE)

```
Iter  900 | Phase 1 | Train: 0.0002
Iter 1000 | Phase 1 | Train: 0.0001
🎓 PHASE TRANSITION
Iter 1001 | Phase 2 | Train: 0.00?? ← THIS IS THE REAL TEST
```

**The question**: Does loss spike at 1001 or stay low?

**Interpretation**:
- Low spike → compositional learning (hypothesis confirmed)
- High spike → memorization (hypothesis refuted)

---

## Experiments Using This Methodology

### Current
1. **pedagogical_curriculum_control**: Control (no Layer 0 constraint)
2. **pedagogical_curriculum_replication**: Replication (same setup)

### Planned
3. **L0-256_bottleneck_test**: With Layer 0 constraint (need to update code)

### Future Comparisons

**Key questions**:
- Does L0-256 bottleneck show better/worse transfer at iteration 1000?
- Is Phase 2 loss lower with constraint (forced primitive learning)?
- Does constrained architecture force compositional learning?

---

## Documentation Updates

### Files Modified
- `experiments/pedagogical_curriculum_control/code/train.py`
- `experiments/pedagogical_curriculum_replication/code/train.py`

### Files Created
- `docs/research/TWO_PHASE_TRAINING_METHODOLOGY.md` (this file)
- `docs/research/VALIDATION_BUG_ANALYSIS.md` (problem documentation)
- `CRITICAL_VALIDATION_BUG.md` (executive summary)

### Files to Update
- ❌ Retract: `docs/research/RAPID_GROKKING_BREAKTHROUGH.md`
- ❌ Retract: `experiments/pedagogical_curriculum_control/runs/run_20251105_164721/RAPID_GROKKING_CASE_STUDY.md`
- ✅ Update: Experiment READMEs to reflect two-phase training

---

## Next Steps

1. **Launch experiments** with two-phase training
2. **Monitor iteration 1000** - critical transition point
3. **Analyze Phase 2 behavior**:
   - Loss spike magnitude?
   - Recovery speed?
   - Final stability?
4. **Compare constrained vs unconstrained**:
   - Does L0-256 bottleneck transfer better?
   - Does forced primitive specialization help?
5. **Document results** - whatever they show (good science accepts all results)

---

## Bottom Line

**This methodology solves the validation problem** by making the validation test PART OF TRAINING.

**If Phase 2 succeeds** (low spike, quick recovery):
- ✅ Confirms compositional learning
- ✅ Validates Hebbian + pedagogy hypothesis
- ✅ Proves model extracts reusable patterns

**If Phase 2 fails** (high spike, no recovery):
- ❌ Refutes compositional learning
- ❌ Model was just memorizing
- ❌ Need to rethink architectural approach

**Either way, we get valid scientific results.**

---

**Status**: Ready to test. Let's see what the model actually learned.
