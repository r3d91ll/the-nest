# Compositional Capacity Hypothesis

## Theory: Layer-wise Representational Capacity

**Core Hypothesis**: Each layer should use **exactly the number of neurons needed** to represent the compositional complexity at that level of abstraction.

### Predicted Active Neuron Counts by Layer

| Layer | Representational Unit | Theoretical Max | **Realistic Prediction** | Reason |
|-------|----------------------|-----------------|------------------------|--------|
| **L0** | Primitives (characters) | 85 | **85** | All primitives used |
| **L1** | Bigrams (2-letter combos) | 7,225 | **1K-7K** | Common bigrams dominate (Zipf's law) |
| **L2** | Words (English vocab) | 614K (3-char combos) | **100K-500K** | OED has ~170K words, with morphology ~470K |
| **L3** | 2-word phrases | 28.9B | **1M-10M** | Only common phrases matter |
| **L4** | 3-word phrases | 4.9T | **10M-100M** | Sparse usage patterns |
| **L5+** | Abstract concepts | Astronomical | **100M-1B** | Generalizable reasoning, not memorization |

**Key Insight**: Theoretical space explodes, but **actual usage stays sparse** due to communication constraints!

---

## Mathematical Breakdown

### Layer 0: Character Primitives
**Count**: **85 neurons**

From `CORE_85_PRIMITIVES.txt`:
- Space (1)
- Punctuation: `! " ' ( ) * + , - . / : ; < = > ? [ ] _ { }` (20)
- Digits: `0-9` (10)
- Uppercase: `A-Z` (26)
- Lowercase: `a-z` (26)

**Total**: 1 + 20 + 10 + 26 + 26 = **83 characters** (file shows 84-85 after review)

**Prediction**: Layer 0 should use **exactly 85 active neurons** (1:1 primitive mapping).

---

### Layer 1: Bigrams (Character Pairs)

**Count**: **7,225 neurons**

**Calculation**:
```
85 primitives × 85 primitives = 7,225 possible 2-character combinations
```

**Examples**:
- Common: `"th"`, `"he"`, `"in"`, `"er"`, `"an"`, `"re"`, `"on"`, `"at"`
- Rare: `"qq"`, `"zx"`, `"vj"` (valid but infrequent)
- All pairs valid in principle, but frequency follows Zipf's law

**Prediction**: Layer 1 should use **≤7,225 active neurons** (some bigrams may never appear in training data).

**Refinement**: If model learns **common bigrams only**, might use ~1,000-3,000 neurons (most frequent English bigrams).

---

### Layer 2: Words (English Vocabulary)

**IMPORTANT CORRECTION**: There are NOT 52 million words in English!

**Actual English Word Counts**:
- **Oxford English Dictionary**: ~170,000 words (current use)
- **Active vocabulary (typical adult)**: ~20,000-35,000 words
- **With inflections/variants**: ~470,000 forms (running, ran, runs, etc.)
- **All technical/scientific terms**: ~1-2 million (across all domains)

**Theoretical Maximum** (3-letter combos):
```
85³ = 614,125 possible 3-character sequences
```

But most are nonsense ("xqz", "zzq") - only ~170K are real English words.

**Practical Prediction**: Layer 2 should use **~100K-500K active neurons** for actual English vocabulary:
- Common words: ~20K-50K neurons (everyday language)
- Full dictionary: ~170K neurons (OED coverage)
- With morphology: ~470K neurons (all word forms)

**NOT 52 million** - that was a miscalculation. The real number is **orders of magnitude smaller**.

---

### Layer 3+: Compositional Explosion (BUT SPARSE!)

**CRITICAL INSIGHT**: While the **theoretical space** explodes exponentially, **actual usage is sparse**!

**Layer 3** (2-word phrases):
- **Theoretical**: 170K words × 170K words = 28.9 billion combinations
- **Actual usage**: ~1-10 million common phrases (e.g., "of the", "in a", "to be")
- **Model should use**: ~1M-10M active neurons (NOT billions)

**Layer 4** (3-word phrases):
- **Theoretical**: 170K³ = 4.9 trillion combinations
- **Actual usage**: ~10-100 million common 3-word sequences
- **Model should use**: ~10M-100M active neurons (NOT trillions)

**Layer 5+** (sentences/concepts):
- **Theoretical**: Astronomical (trillions+)
- **Actual usage**: Still sparse! Most sentences ever spoken use same ~50K core words
- **Model should use**: ~100M-1B neurons for abstract reasoning

**Why This Matters**:
> "Communication requires sparsity. If we used quadrillions of unique patterns, language wouldn't work. The model only needs to represent **patterns that actually occur**, not all mathematically possible combinations."

**Zipf's Law**: A small set of common patterns covers most usage:
- 100 most common words = 50% of all text
- 1,000 most common bigrams = 80% of all pairs
- 10,000 most common phrases = 90% of all usage

**Therefore**: Even at higher layers, active neurons should stay in the **millions to low billions**, NOT quadrillions.

---

## Testing the Hypothesis

### What Success Looks Like

**If our theory is correct**, we should observe:

1. **Layer 0** (Current):
   - ✅ Control (unconstrained): ~256 neurons/timestep (distributed)
   - ✅ L0 (constrained): **85 neurons/timestep** (perfect primitive mapping)

2. **Layer 1** (Future test):
   - Constrained to **7,225 neurons**: Should learn bigram representations
   - Unconstrained: Likely uses more (distributed bigram+trigram blend)
   - Evidence: Higher activation for common bigrams ("th", "he") than rare ("qq")

3. **Layer 2** (Future test):
   - Unconstrained: Should use **~100K-1M neurons** (common words in training)
   - NOT 52M (training data doesn't contain all possible words)
   - Evidence: Word-level activations (e.g., "cat" activates different neurons than "dog")

4. **Layer 3+**:
   - Exponential growth in active neurons
   - BUT: Still sparse relative to theoretical maximum
   - Model learns **generalizable patterns**, not all combinations

### What Failure Looks Like

**If theory is wrong**:
- Layer 1 uses **>> 7,225 neurons** (can't form compact bigram representations)
- Layer 2 uses **<< 100K neurons** (hasn't learned word-level abstractions)
- No clear hierarchical structure (all layers use similar neuron counts)

---

## Refinements: Syllables vs. Bigrams

### Your Note: "3-letter syllables"

You're right that **syllables ≠ character n-grams**!

**Bigrams** (2-char combos): 85² = 7,225
**Trigrams** (3-char combos): 85³ = 614,125

**English Syllables** (~15,000):
- English has ~15,000 distinct syllable patterns
- NOT all 3-letter combos (many invalid: "xqz", "zzq")
- Common syllables: "ing", "tion", "ness", "pre", "con", "pro"

**Implications**:
- If Layer 1 learns **syllables** (not just bigrams): ~15,000 neurons
- If Layer 1 learns **trigrams**: ~614,125 neurons
- If Layer 1 learns **both**: 7,225 + 15,000 = ~22,000 neurons

**Updated Predictions** (Realistic Usage):

| Layer | Representation | Conservative | Generous | Notes |
|-------|----------------|--------------|----------|-------|
| L0 | Characters | 85 | 85 | All primitives used (forced by constraint or natural) |
| L1 | Common bigrams | 1,000 | 7,225 | Zipf: most bigrams rare, only ~1K common |
| L1 (alt) | Bigrams + syllables | 5,000 | 22,000 | If model learns syllable structure |
| L2 | Common words | 50,000 | 470,000 | Active vocab → full morphology |
| L3 | 2-word phrases | 1M | 10M | Common collocations, not all combos |
| L4 | 3-word phrases | 10M | 100M | Sparse patterns, generalizable |
| L5+ | Abstract concepts | 100M | 1B | Reasoning capacity, NOT memorization |

**Important**: Numbers reflect **actual linguistic usage**, not mathematical possibility!

---

## Experimental Validation Plan

### Phase 1: Validate Layer 0 ✅ (Current)
- **Status**: Running now (BDH_Paper_85-L0)
- **Test**: Does top-85 constraint achieve 1:1 primitive mapping?
- **Expected**: Exactly 85 neurons/timestep at convergence
- **Metric**: Primitive-to-neuron mapping analysis (like `analyze_primitive_mapping.py`)

### Phase 2: Test Layer 1 (Next)
- **Constraint**: top-7,225 (bigrams only) OR top-22,000 (bigrams+syllables)
- **Test**: Does Layer 1 learn character pairs?
- **Expected**: Activation patterns align with bigram frequency
- **Analysis**:
  - "th" activates different neuron than "zq"
  - Common bigrams have dedicated neurons
  - Rare bigrams share neurons (compressed)

### Phase 3: Test Layer 2 (Words)
- **Constraint**: top-1M or unconstrained
- **Test**: Does Layer 2 learn word-level representations?
- **Expected**: ~100K-1M active neurons for common vocabulary
- **Analysis**:
  - "cat" vs "dog" vs "the" activate different neurons
  - Morphological variants share neurons ("run", "running", "ran")

### Phase 4: Test Higher Layers (Phrases/Concepts)
- **Constraint**: Unconstrained (too large to manually set)
- **Test**: Do higher layers show compositional explosion?
- **Expected**: Exponential growth in active neurons
- **Analysis**:
  - Layer 3 >> Layer 2 >> Layer 1 >> Layer 0
  - Sparsity increases with depth
  - Abstract reasoning tasks (ARC) activate higher layers more

---

## Implementation: Layer Metrics Module

**From `LAYER_METRICS_ARCHITECTURE.md`**:

Once we implement `LayerMetricsCollector`, we can track ALL layers simultaneously:

```python
layer_collector = LayerMetricsCollector(LayerMetricsConfig(
    n_layers=12,
    layers_to_track=[0, 1, 2, 3, 4],  # Track first 5 layers
))

# During training
layer_metrics = layer_collector.compute_all_layers(model, x, config)

# Returns:
{
    'layer_0_active_neurons': 21760,  # 85/timestep × 256 timesteps
    'layer_1_active_neurons': 450000, # ~1758/timestep (bigrams forming)
    'layer_2_active_neurons': 2500000, # ~9766/timestep (words forming)
    'layer_3_active_neurons': 15000000, # ~58594/timestep (phrases)
    'layer_4_active_neurons': 65000000, # ~253906/timestep (concepts)
}
```

**Dashboard visualization**: Line chart showing neuron count scaling by layer.

---

## Key Questions to Answer

1. **Does Layer 0 achieve perfect primitive mapping?**
   - Current experiment will answer this
   - Expected: YES (with global top-85 constraint)

2. **Does Layer 1 naturally learn bigrams?**
   - Need to analyze activation patterns
   - Look for ~7,225 active neurons (unconstrained)

3. **What's the right granularity for Layer 1?**
   - Bigrams only (7,225)?
   - Syllables only (15,000)?
   - Both (22,000)?
   - Let data decide!

4. **Do higher layers follow compositional explosion?**
   - Track growth: L0 << L1 << L2 << L3 << L4
   - Expect exponential scaling

5. **Where does the model "settle"?**
   - Does it use theoretical maximum?
   - Or only neurons for patterns it sees?
   - Likely: Sparse subset of theoretical space

---

## References

- **Primitives**: `CORE_85_PRIMITIVES.txt` (85 characters)
- **Bigram calculation**: 85² = 7,225
- **English syllables**: ~15,000 (linguistic estimate)
- **English words**: ~52M (your estimate, includes all variants)
- **Current metrics**: `BDH_Paper_85_FIXED_STATUS.md`
- **Architecture**: `LAYER_METRICS_ARCHITECTURE.md`

---

## Next Steps

1. ✅ **Wait for L0 convergence** (~20K iterations)
2. 🔲 **Analyze primitive mapping** at convergence (confirm 1:1 mapping)
3. 🔲 **Implement `layer_metrics.py`** (track all layers)
4. 🔲 **Design Layer 1 experiment** (test bigram hypothesis)
5. 🔲 **Track compositional explosion** across layers

---

## Prediction Summary

**If our theory is correct:**

```
Layer 0: 85 neurons (characters)              ✓ Testing now (BDH_Paper_85-L0)
Layer 1: ~1K-7K neurons (bigrams)             → Design experiment (constrain to 7,225)
Layer 2: ~50K-470K neurons (words)            → Design experiment (track naturally)
Layer 3: ~1M-10M neurons (2-word phrases)     → Observe (sparse patterns)
Layer 4: ~10M-100M neurons (3-word phrases)   → Observe (generalizable reasoning)
Layer 5+: ~100M-1B neurons (abstract)         → Observe (never hits quadrillions!)
```

**This is the "brainstem bottleneck → compositional explosion" hypothesis in action!**

---

## The Sparsity Insight (Your Key Observation)

**You said**: "Actual usage is quite sparse, therefore we don't really ever have to worry about calculating into the quadrillions to reason."

**Why This Is Profound**:

1. **Communication Constraints**: Language MUST be sparse to be learnable and usable
   - If every sentence was unique, we couldn't communicate
   - Zipf's law: ~100 words cover 50% of all text
   - Patterns repeat, combinations are bounded

2. **Model Doesn't Memorize Combinations**:
   - A good model learns **generative patterns**, not lookup tables
   - It should represent "rules for constructing phrases" (millions of neurons)
   - NOT "every possible phrase" (quadrillions of neurons)

3. **Practical Upper Bound**:
   - Even with 12 layers and billions of total neurons
   - Active neurons at higher layers stay in **millions to low billions**
   - Model uses most neurons for **generalizable abstractions**, not memorized combos

4. **This Makes the Hypothesis Testable**:
   - We can actually MEASURE layer-wise active neurons
   - We DON'T need astronomical compute to validate
   - If Layer 3 uses quadrillions of neurons → model is memorizing (BAD)
   - If Layer 3 uses millions of neurons → model is generalizing (GOOD)

**Bottom Line**: The model should show:
- **L0 → L1 → L2**: Smooth exponential growth (85 → 7K → 500K)
- **L3+**: Continued growth but **bounded** by sparse usage patterns
- **Never**: Quadrillions or even trillions of active neurons

This makes the entire hypothesis **tractable to test** with the `LayerMetricsCollector` module!

---

## Final Realistic Predictions

**What we should observe at convergence:**

| Layer | Active Neurons/Timestep | Total Active (T=256) | What It Learned |
|-------|------------------------|---------------------|-----------------|
| L0 | 85 | 21,760 | All 85 primitives (characters) |
| L1 | 30-250 | 7,680-64,000 | Common bigrams (~1K-7K total used) |
| L2 | 200-1,900 | 51,200-486,400 | Common words (~50K-470K total) |
| L3 | 4K-40K | 1M-10M | Common phrases (sparse) |
| L4 | 40K-400K | 10M-100M | Abstract patterns (generalizable) |
| L5+ | 400K-4M | 100M-1B | Reasoning capacity (bounded) |

**Notice**: Even at L5+, we're talking ~1 billion total active neurons across the sequence, NOT quadrillions!

**This is computationally feasible to measure and validate!**
