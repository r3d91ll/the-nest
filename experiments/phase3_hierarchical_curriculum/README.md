# Phase 3: Hierarchical Curriculum with Sparse Activation Constraint

**Status**: Design Phase (README first, code after approval)

**Experiment ID**: `phase3_hierarchical_curriculum`

**Created**: 2025-11-03

---

## Research Question

**Does a Layer 0 activation constraint (256 active neurons, spatially unconstrained) combined with hierarchical curriculum learning produce:**

1. Natural sparse activation patterns matching corpus statistics?
2. Faster convergence/grokking through mathematical noise constraint?
3. Hierarchical layer specialization (characters → syllables → words → grammar → concepts)?
4. Emergent vocabulary discovery (model learns its own output vocabulary size)?

---

## Hypothesis

**Primary Hypothesis**: Constraining Layer 0 to a maximum of 256 active neurons (while allowing spatial self-organization in full 1024-dimensional space) creates a cascading mathematical limit that:

- Reduces noise in upper layers through combinatorial constraint
- Enables faster consolidation (grokking) via sparse representations
- Produces natural hierarchical structure matching curriculum levels
- Allows corpus-determined vocabulary discovery (not pre-imposed)

**Key Architectural Insight**: "If all potential combinations had meaning, there would be no meaning" - sparsity creates clarity.

**Contrast with Phase 2**: Phase 2 artificially concentrated 256 neurons in the CENTER of Layer 0. Phase 3 allows those 256 active neurons to self-organize ANYWHERE in the 1024-dimensional space.

---

## Critical Terminology

**NEURONS vs DIMENSIONS** (do not confuse!):

- **Neurons**: The objects themselves (e.g., 1,024 neurons in a layer with n_embd=1024)
- **Dimensions**: The connection space (1,024-dimensional vector space)
- **Each neuron can connect to any other neuron in ANY of the 1,024 dimensions**

**Layer 0 Constraint**:
- **Constrained**: Maximum 256 active neurons (object count)
- **Unconstrained**: Spatial location in 1,024-dimensional space (self-organization allowed)
- **Result**: Information bottleneck without geometric restriction

---

## The Combinatorial Cascade

### Mathematical Limit Propagation

**Layer 0: 256 Active Neurons (Imposed Constraint)**
- Theoretical: 1,024 neurons available
- Actual: Maximum 256 can be active
- Exists in: Full 1,024-dimensional space
- Self-organizes: Anywhere in that space

**Layer 1: Syllable Fragments**
- Theoretical maximum: 256² = 65,536 possible combinations
- Actual (corpus-pruned): ~5,000-15,000 syllables that exist in training corpus
- Natural emergence: Meaningless combinations don't appear in corpus

**Layer 2: Words (+ Math Starts Here)**
- Theoretical maximum: Based on Layer 1 combinations (millions)
- Actual (corpus-based): Unique words in corpus + 10k out-of-vocabulary ≈ 50k-200k
- Math introduction: Earliest level where mathematical expressions can form

**Layer 3+: Grammar/Sentences/Concepts**
- Theoretical: Exponentially exploding
- Actual: "Significantly less than maximum because of constraint"
- Principle: "Not too quiet, not too loud, just right" (Goldilocks sparsity)

### The "Separation Creates Clarity" Principle

- **Too sparse** (e.g., 10 active neurons): Can't express complex ideas
- **Too dense** (all neurons active): Pure noise, no signal
- **Just right** (corpus-determined sparsity): Meaningful representations

---

## Hierarchical Curriculum Structure

### Per-Iteration Learning Pattern

**Each training iteration presents ALL abstraction levels simultaneously:**

```
ITERATION i:
1. Characters (256, ordered variation)     ← Always all present, foundation + counting primitive
2. Syllables (extracted from vocab)        ← Built from this iteration's words
3. Words (corpus + 10k OOV)                ← Vocabulary priming
4. Grammar Focus (ONE concept, unlabeled)  ← Implicit via vocabulary grouping
5. Sentences (100 using that grammar)      ← Contextual examples
6. Paragraphs (more abstract vocabulary)   ← Progressive complexity
7. Chapters/Books (highest abstraction)    ← Mastery level (War and Peace, Calculus)
```

### The Counting Primitive (Layer 0 Teaching Mechanism)

**Discovery**: Character order variation teaches counting through inference.

**Mechanism**:

Every iteration presents all 256 characters in the order they appear in that iteration's content, repeated N times:

```python
# Iteration 1: Start with 1st character from content
chars = extract_char_order(iteration_1_content)  # e.g., "Tabc..."
layer0_sequence = chars * 1  # Present once, count = 1

# Iteration 2: Start with 2nd character from content
chars = extract_char_order(iteration_2_content)  # e.g., "habc..."
layer0_sequence = chars * 2  # Present twice, count = 2

# ...

# Iteration 10: Start with 10th character
chars = extract_char_order(iteration_10_content)
layer0_sequence = chars * 10  # Present 10 times, count = 10

# After iteration 10: "Count +1, New value 11"
# Iteration 11: Cycle back to 1st char position, but count = 11
chars = extract_char_order(iteration_11_content)  # Starts with 1st char again
layer0_sequence = chars * 11  # Present 11 times, count = 11
```

**Pattern Recognition**:
- **Spatial variation**: Starting character position cycles every 10 iterations (1st, 2nd, ..., 10th, 1st, ...)
- **Repetition count**: Monotonically increases across all 10,000 iterations (1, 2, 3, ..., 10000)
- **Inference learning**: Model learns "more repetitions = higher count" without explicit labels
- **Primitive encoding**: Counting emerges from pattern recognition, not symbolic instruction

**Why This Works**:
- The 256 character primitives are the most stable signals (always present)
- Repetition variation is the ONLY changing feature across iterations
- Hebbian learning strengthens "repetition count → numeric representation" pathways
- By iteration 10,000, model has learned counting through pure pattern exposure

**Key Insight**: "The pattern teaches the model how to count by inference" - no explicit COUNT token needed, just systematic variation of a primitive pattern.

### Grammar Teaching Strategy

**One concept per iteration with explicit labels:**

- **Iteration N**: 100 NOUNS (labeled) + 100 sentences using those nouns
- **Iteration N+1**: 100 ADJECTIVES (labeled) + 100 sentences using those adjectives
- **Iteration N+2**: 100 VERBS (labeled) + 100 sentences using those verbs

**Rationale**: Explicit part-of-speech labels teach linguistic structure, preventing cognitive overload.

### Vocabulary Progression (Concrete → Abstract)

**Level 0-1: Concrete words**
- Characters: a, b, c, 1, 2, 3
- Syllables: -ing, -tion, pre-, un-
- Simple words: cat, dog, tree, house

**Level 2-3: Intermediate words**
- Basic math: plus, minus, equals, sum
- Common verbs: run, jump, think, feel
- Descriptive: big, small, red, blue

**Level 4-5: Abstract concepts**
- Complex nouns: justice, freedom, democracy
- Advanced math: derivative, integral, limit
- Literary: juxtaposition, metaphor, allegory

**Level 6: Mastery**
- Full texts: War and Peace, advanced calculus problems
- Challenge: "Here's the text, here's the problem, solve it"

---

## Experimental Design

### Model Architecture

**Same as Phase 1/2 (for comparison)**:
- 16 layers × 1,024 embedding dimension × 16 attention heads
- ~403M parameters total
- Hebbian learning: sparse activation strengthens synapses
- Byte-level encoding: 256 input vocabulary (0-255)

**New Addition**:
- **Layer 0 Constraint**: Top-k activation limiting (k=256)
  - Mechanism: After Layer 0 forward pass, select top-256 activated neurons
  - Zero out: All other neuron activations
  - Allows: Spatial self-organization in 1024D space

### Training Configuration

**Hyperparameters** (tentative, subject to validation):
- Batch size: 1
- Block size: 256-512 tokens
- Learning rate: 1e-3 → 1e-4 (cosine decay)
- Max iterations: 100,000+
- Gradient clipping: 1.0

**Pedagogy Primitive**:
```python
PedagogyPrimitive(
    name="Phase 3: Hierarchical Curriculum with Sparse Activation",
    description="Layer 0 activation constraint (256 neurons, spatially unconstrained) + hierarchical curriculum",
    layer0_constraint=Layer0Constraint(
        enabled=True,
        center_neurons=256,  # Max active neurons (NOT spatial constraint)
        strategy="top_k_activation"  # New strategy: keep top-k activations
    ),
    curriculum=CurriculumStrategy(
        enabled=True,
        type="hierarchical_progressive",
        levels={
            "0": {"name": "Characters", "abstraction": "primitive"},
            "1": {"name": "Syllables", "abstraction": "fragments"},
            "2": {"name": "Words + Math", "abstraction": "concrete"},
            "3": {"name": "Grammar", "abstraction": "structure"},
            "4": {"name": "Sentences", "abstraction": "intermediate"},
            "5": {"name": "Paragraphs", "abstraction": "abstract"},
            "6": {"name": "Chapters/Books", "abstraction": "mastery"}
        }
    ),
    training_approach="hierarchical_sparse_activation"
)
```

### Corpus Composition

**Base Corpus** (to be determined):
- Option 1: Reuse phase1 liberal education data
- Option 2: New curated corpus for hierarchical learning
- Option 3: Hybrid (base from phase1 + new structured data)

**Vocabulary List**:
- Unique words from corpus
- + 10,000 out-of-vocabulary words (common English)
- Target size: ~50k-200k total words

**Syllable List**:
- Extracted from vocabulary list using syllabification
- Method: CMU Pronouncing Dictionary (phoneme-based) or rule-based
- Expected size: ~10k-15k unique syllables

**Grammar Corpus**:
- 100 random sentences per part-of-speech category
- Categories: nouns, verbs, adjectives, adverbs, prepositions, conjunctions
- Labels: Explicit part-of-speech tags for supervised structure learning

### Metrics and Validation

**Primary Metrics**:
1. **Sparse Activation Patterns**: Track active neuron count per layer
2. **Layer Specialization**: Which layers activate for characters/syllables/words/grammar?
3. **Convergence Speed**: Does constraint accelerate grokking?
4. **Vocabulary Discovery**: Does model learn natural vocabulary size from corpus?

**Dashboard Monitoring**:
- Layer-wise activation counts (real-time)
- Sparse activation heatmaps
- Curriculum level progression
- Loss curves per abstraction level

**Checkpoints**:
- Save every 1,000 iterations
- Grokking detection criteria (if applicable)
- Pedagogy metadata in all checkpoints

---

## Expected Outcomes

### If Hypothesis Is Correct

1. **Natural Sparse Activation**:
   - Layer 0: Exactly 256 active neurons (enforced)
   - Layer 1: ~5k-15k active neurons (corpus-determined)
   - Layer 2: ~50k-200k active neurons (corpus-determined)
   - Upper layers: Progressively sparser as abstraction increases

2. **Faster Convergence**:
   - Mathematical constraint reduces noise
   - Sparse representations converge faster
   - Potential grokking at earlier iterations than phase2

3. **Hierarchical Layer Specialization**:
   - Layer 0-1: Character and syllable primitives
   - Layer 2-3: Word formation and basic grammar
   - Layer 4-5: Sentence structure and abstract concepts
   - Layer 6+: Highest-level reasoning

4. **Emergent Vocabulary Size**:
   - Model discovers natural vocabulary (~1-2M tokens across all levels)
   - Not pre-imposed by architecture
   - Matches corpus statistics

### If Hypothesis Is Wrong

**Potential failure modes**:
- Layer 0 constraint too restrictive → underfitting
- No natural sparsity in upper layers → dense activation persists
- No faster convergence → constraint doesn't help grokking
- No hierarchical specialization → all layers learn same patterns

**What we'll learn either way**: Whether architectural constraints can induce emergent structure, or if structure must be explicitly engineered.

---

## Comparison to Previous Phases

### Phase 1: Text Enrichment (Unconstrained)
- No Layer 0 constraint
- Progressive curriculum (6 levels)
- Result: Layer specialization emerged naturally

### Phase 2: Grokking Study (Wrong Constraint)
- Layer 0 constraint: 256 neurons in CENTER (spatial constraint)
- Curriculum cycling
- Result: Artificial geometric restriction, not natural sparsity

### Phase 3: Hierarchical Curriculum (Correct Constraint)
- Layer 0 constraint: 256 ACTIVE neurons, spatially self-organized
- Hierarchical curriculum with explicit grammar labels
- Hypothesis: Natural sparsity + faster convergence + emergent structure

---

## Implementation Tasks (NOT YET STARTED)

### 1. Corpus Preparation
- [ ] Create vocabulary list (corpus + 10k OOV)
- [ ] Extract syllable list from vocabulary
- [ ] Analyze corpus statistics (sizes, distributions)
- [ ] Select grammar sentences (100 per category)

### 2. Data Pipeline
- [ ] Syllabification implementation (CMU Dict or rule-based)
- [ ] Iteration pattern generator (char → syllable → word → grammar → sentence → paragraph)
- [ ] Vocabulary priming system
- [ ] Grammar labeling system

### 3. Model Modifications
- [ ] Implement Layer 0 top-k activation constraint
- [ ] Add per-layer activation tracking
- [ ] Sparse activation metrics logging

### 4. Training Script
- [ ] Hierarchical curriculum loader
- [ ] Per-iteration data construction
- [ ] Multi-level loss functions (optional)
- [ ] Pedagogy metadata saving

### 5. Dashboard Integration
- [ ] Sparse activation visualization
- [ ] Layer-wise neuron activity heatmaps
- [ ] Curriculum level tracking
- [ ] Vocabulary discovery metrics

---

## Hardware Configuration

**GPU Allocation**:
- Primary: RTX 4090 (24GB VRAM)
- Model size: ~403M params = ~1.5GB
- Plenty of headroom for 1024D embeddings

**Dashboard Port**: 8050 (or 8049 if occupied)

**Estimated Training Time**:
- 100k iterations @ ~0.5 sec/iter = ~14 hours
- With curriculum overhead: ~20-30 hours total

---

## Open Questions (To Resolve Before Implementation)

1. **Syllabification Method**: CMU Dict (accurate) vs rule-based (flexible)?
2. **Corpus Source**: Reuse phase1 data or create new?
3. **Top-k Implementation**: Hard cutoff or soft (temperature-based)?
4. **Grammar Labels**: How to encode in training data?
5. **Multi-level Loss**: Single loss or per-abstraction-level losses?
6. **Vocabulary Size Target**: 50k? 100k? 200k? Or data-driven?

---

## References

- Phase 1: `experiments/phase1_text_enrichment/` - Natural layer specialization
- Phase 2: `experiments/phase2_grokking_study/` - Curriculum cycling
- Pedagogy Primitive: `src/utils/pedagogy_schema.py` - Training strategy schema
- BDH Architecture: `bdh.py` - Core model (Hebbian + sparse activation)

---

## Notes

**Architectural Philosophy**: "Neurons are objects, dimensions are connection space. Don't confuse them."

**Design Principle**: Define primitives correctly first (pedagogy, corpus structure, constraint mechanism), then grow compositionally.

**Empirical Approach**: Build, measure, validate. Theory follows results, not vice versa.

---

**Next Steps**: Review and approve this README, then proceed to corpus preparation (Task 1).
