# Phase 3 Design Rationale: Why Curriculum Cycling with Syllables

## The Problem We're Solving

**Phase 1 & 2 Results**: Dense activation (66-100% of neurons active)
- NO sparse primitives found
- Hypothesis REJECTED at 2/5 grokking

**Key Questions**:
1. Is dense activation caused by multimodal complexity?
2. Is it caused by random sampling (no compositional pressure)?
3. Can we induce sparsity through curriculum design?

## The Critical Insight: Syllables Matter

### Original Flawed Design

```
L0: Characters (a, b, c)
         ↓ (HUGE GAP!)
L1: Words (cat, misaligned)  ← Model has no bridge!
```

**Problem**: How does the model learn that "misaligned" = "mis" + "align"?
- If it only sees characters → words, there's no intermediate compositional step
- Model might memorize "misaligned" as a single unit, not learn reusable parts

### Corrected Design with Syllables

```
L0: Characters (a, b, c, m, i, s)
         ↓ (compose)
L1: Syllables (mis, pre, ing, ba, ca)  ← CRITICAL BRIDGE!
         ↓ (compose)
L2: Words (miss, misalign, prefix)
         ↓ (compose)
L3: Sentences (The data is misaligned.)
```

**Solution**: Syllables provide the compositional bridge
- Model learns "mis" as a reusable syllable
- Sees "mis" in both "miss" (word) and "mis-align" (prefix)
- Forced to learn compositional reuse, not just memorization

## Why This Should Induce Sparsity

### Theoretical Argument

**Curriculum Cycling Pattern**:
```
Every training cycle:
  Step 1: See characters (m, i, s, a, l, i, g, n)
  Step 2: See syllables (mis, al, ign)
  Step 3: See words (miss, align, misalign)
  Step 4: See sentences (The data is misaligned.)
  ...repeat...
```

**Compositional Pressure**:
- Early model layers MUST learn character detectors (L0 data comes first every cycle)
- Mid layers MUST learn syllable composers (L1 data immediately follows)
- Later layers MUST learn word composers (L2 data builds on L1)
- Model CANNOT skip steps - no shortcut to complex patterns

**Expected Result**: Sparse, hierarchical representations
- Layer 0: ~100-500 character neurons (1-5% active)
- Layer 1-2: ~500-2000 syllable neurons (5-15% active)
- Layer 3-4: ~2000-5000 word neurons (10-20% active)
- Layer 5+: Higher composition neurons (15-30% active)

### Contrast with Phase 1/2

**Phase 1/2: Random Sampling**
```
Iteration 1: Complex algorithm
Iteration 2: Letter "a"
Iteration 3: Medium function
→ No pressure to build hierarchically
→ Model uses all neurons to handle unpredictable complexity
→ Result: 66-100% active (dense)
```

**Phase 3: Curriculum Cycling**
```
Iteration 1: Characters
Iteration 2: Syllables
Iteration 3: Words
Iteration 4: Sentences
Iteration 5: Characters (repeat)
→ Constant pressure to reuse lower-level primitives
→ Model MUST build hierarchically
→ Prediction: 1-30% active (sparse)
```

## Example: The "miss" Case Study

### How the Model Should Learn

**Cycle 1, Level 1 (Syllables)**:
```
Input: "mis", "ba", "ca", "pre", "al"
Model learns: Syllable detectors in Layer 1-2
```

**Cycle 1, Level 2 (Words)**:
```
Input: "miss", "align", "prefix"
Model learns:
  - "miss" activates "mis" + "s" syllable neurons
  - "prefix" activates "pre" + "fix" syllable neurons
  - Word neurons in Layer 3 REUSE syllable neurons from Layer 1-2
```

**Cycle 1, Level 3 (Sentences)**:
```
Input: "The data is misaligned."
Model learns:
  - "misaligned" activates "mis" + "align" + "ed" neurons
  - Sentence neurons REUSE word and syllable neurons
```

**Cycle 2: Repeat**:
```
Syllables reinforced → Words reinforced → Sentences reinforced
Primitive neurons get stronger, not replaced
```

### Why This Forces Sparsity

**If model tries to be dense** (use all neurons):
- Can't specialize different layers for different composition levels
- Wastes capacity by not reusing primitives
- Higher layers have to re-learn everything from scratch

**If model uses sparse composition** (our prediction):
- Early layers: Character and syllable specialists (sparse)
- Mid layers: Word specialists that REUSE syllables (sparse)
- Late layers: Sentence specialists that REUSE words (sparse)
- Total active: Much lower, but more powerful through composition

## Comparison to Phase 1/2

| Aspect | Phase 1/2 (Random) | Phase 3 (Curriculum) |
|--------|-------------------|---------------------|
| **Sampling** | Uniform random | Sequential L0→L6 |
| **Syllable level** | ❌ Missing | ✅ Level 1 (critical!) |
| **Compositional pressure** | ❌ None | ✅ Strong |
| **Expected sparsity** | Dense (66-100%) | Sparse (1-30%) |
| **Hypothesis test** | Multimodal vs text-only | Random vs curriculum |

## What We'll Learn

### If Phase 3 Shows Sparse Activation (1-30%)

**Conclusion**: Curriculum cycling with syllable bridging INDUCES sparse primitives!

**Implications**:
- Dense activation in Phase 1/2 was due to random sampling, not multimodality
- Compositional pressure is necessary for primitive formation
- Syllable level is critical - can't skip from characters to words
- BDH CAN learn sparse primitives with proper training regime

**Next Step**: Apply curriculum cycling to Phase 2 (multimodal) to test if it works there too

### If Phase 3 ALSO Shows Dense Activation (66-100%)

**Conclusion**: BDH architecture inherently tends towards dense representations

**Implications**:
- Neither multimodal removal NOR curriculum cycling induces sparsity
- May need architectural changes (L1 penalty, explicit sparsity constraints)
- Or accept that BDH uses distributed representations, not sparse primitives
- Hypothesis about sparse primitive grounding may be incorrect

## Key Innovation: Syllable Level

**This is the most important design decision in Phase 3.**

Without syllables:
- Characters → Words is too big a jump
- Model has no pressure to learn compositional reuse
- Likely results in dense memorization

With syllables:
- Characters → Syllables → Words provides smooth progression
- Forces model to learn that complex words are built from reusable parts
- "mis" appears in "miss", "misalign", "mismatch" → MUST reuse
- Natural pressure towards sparse, compositional representations

## Timeline

**Design**: Complete (this document)
**Data Generation**: Needed (syllable dataset creation)
**Training**: ~12-18 hours (2 phases: convergence → grokking)
**Analysis**: ~4 hours (activation pattern analysis)
**Total**: ~1-2 days from approval to results

## Approval Checklist

- [x] Research question defined
- [x] Hypothesis stated (curriculum → sparsity)
- [x] 7-level curriculum designed (L0-L6)
- [x] Syllable level justified (critical bridge!)
- [x] Expected outcomes specified
- [x] Comparison to Phase 1/2 documented
- [ ] User approval to proceed
- [ ] Data generation (syllable dataset)
- [ ] Training scripts implementation
- [ ] Dashboard integration

**Ready for approval and implementation.**
