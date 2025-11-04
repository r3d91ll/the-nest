# Phase 3: Hierarchical Sparse Curriculum with Layer 0 Constraint

**Status**: Design Phase (README updated with revised scope)

**Created**: 2025-11-03

**Updated**: 2025-11-04 (Scope revised: 10k iterations, foundational skill focus)

---

## Training Philosophy: Pre-Training vs Continuous Training

**This experiment is PRE-TRAINING** - establishing foundational structure:
- **Goal**: "Fresh graduate" level - broad textbook knowledge, ready to learn through practice
- **Scope**: 10,000 iterations, ~50-60 GB dataset
- **Focus**: GROK foundational skills (logic, math, reason, ethics, civics, programming basics)
- **Outcome**: Model learns to READ and WRITE, establishes synaptic structure

**After pre-training → Continuous Training** (future work):
- Hebbian learning strengthens connections through USE
- Practice on real tasks (code, research, problem-solving)
- Skills develop through inference, not just passive training
- Model continues learning biologically (like humans do)

**Analogy**:
- Pre-training = Learning to read/write in school (ages 5-18)
- Continuous training = Building expertise through practice (ages 18+)

---

## Research Question

**Does a Layer 0 activation constraint (256 active neurons, self-organizing spatially) combined with hierarchical curriculum learning produce:**

1. **Faster consolidation/grokking** compared to unconstrained training?
2. **Natural hierarchical layer specialization** matching linguistic abstraction levels?
3. **Corpus-determined sparse activation patterns** at each layer?
4. **Mathematical noise constraint** that propagates up the network?
5. **Emergent vocabulary discovery** rather than pre-imposed output dimensionality?

---

## Core Hypothesis

**The "Goldilocks Sparsity" Principle:**

> "If all potential combinations had meaning, there would be no meaning. It is the separation that creates clarity, not too quiet, not too loud, just right."

**Layer 0 constraint creates a cascading mathematical limit:**

```
Layer 0: 256 active neurons (imposed constraint, spatial self-organization)
    ↓
Layer 1: max 256² = 65,536 combinations (corpus prunes to ~10k syllables)
    ↓
Layer 2: max ~10k² combinations (corpus prunes to ~100k words)
    ↓
Layer 3+: exponential potential, corpus-constrained actuals
    ↓
Result: Sparse activation = clarity, full activation = noise
```

**Key Innovation over Phase 2:**

Phase 2 constrained Layer 0 neurons to the **center** of the embedding space (spatial centralization). This was a mistake - it prevented the model from using the full vector space for meaningful organization.

**Phase 3 Correction:**
- Constraint: **Maximum 256 active neurons** at Layer 0
- Freedom: **Neurons can organize anywhere** in the 1024D space
- Result: Self-organized representation using full vector space capacity

---

## Architectural Insights

### 1. Neurons vs Dimensions (CRITICAL - Do Not Confuse!)

**CORRECTED ARCHITECTURE:**

```python
embedding_dim = 1024           # Size of vector representations (DIMENSIONS)
layer_0_primitives = 256       # Number of active primitive processors (NEURONS)
primitive_to_dim_ratio = 4:1   # Design heuristic (256 × 4 = 1024)
```

**EXPLANATION:**
- **Neurons** = Processing units that transform inputs (256 primitives at Layer 0)
- **Dimensions** = Size of the vector space for representations (1024D)
- **Relationship** = 4:1 ratio provides geometric headroom for semantic organization

**Why This Matters:**
- 256 primitives need 1024 dimensions to find optimal semantic positions
- More dimensional space = finer semantic distinctions possible
- Spatial freedom enables meaning through geometry and distance

### 2. Combinatorial Cascade with Corpus Pruning

**Theoretical maximum vs. actual usage:**

| Layer | Abstraction Level | Theoretical Max | Corpus-Pruned Actual | Sparsity Ratio |
|-------|-------------------|-----------------|----------------------|----------------|
| 0 | Characters | 256 | 256 (all used) | 100% |
| 1 | Syllables | 65,536 | ~10,000 | ~15% |
| 2 | Words | ~100M | ~100,000 | ~0.1% |
| 3 | Grammar structures | ~10B | ~1M | ~0.01% |
| 4+ | Sentences/concepts | Astronomical | Corpus-determined | <<0.01% |

**The corpus naturally prunes meaningless combinations**, creating sparse, interpretable representations.

### 3. Spatial Freedom Enables Semantic Organization

**CORE PRINCIPLE:** Meaning is defined by geometry and distance in vector space.

**Why 256 Primitives Need 1024 Dimensions:**
- Primitives need spatial freedom to find optimal semantic positions
- Distance relationships encode meaning relationships
- Constraining spatial location = constraining semantic capacity
- Layer 0 geometry supports all higher-layer semantic abstractions

**Phase 2 Mistake (Double Constraint):**
- ✅ Constraint count: 256 active neurons (GOOD)
- ❌ Constraint location: Center of space only (BAD)
- ❌ Result: Prevented optimal semantic positioning

**Phase 3 Correction (Single Constraint):**
- ✅ Constraint count: 256 active neurons (GOOD)
- ✅ Spatial freedom: Organize anywhere in 1024D space (GOOD)
- ✅ Result: Self-organized optimal semantic geometry

### 4. The 4:1 Design Principle

**Primitive-to-Dimension Ratio:**
- 256 primitives (processing units)
- 1024 dimensions (vector space size)
- Ratio: 4:1 (256 × 4 = 1024)

**Why 4:1?**
- Provides geometric headroom for complex semantic relationships
- Conservative starting point (may optimize based on needs)
- More dimensional space = finer semantic distinctions possible
- Allows primitives to self-organize without collision

### 5. Output Vocabulary = Discovered, Not Imposed

**Traditional transformers:**
- Pre-define vocab (e.g., 50k BPE tokens)
- Fixed output dimensionality
- Model must fit concepts into pre-imposed structure

**Phase 3 BDH:**
- Vocabulary emerges from corpus analysis
- **Output vocab = active neurons in final layer** (naturally bounded by architecture)
- Model discovers natural vocabulary size through learning
- Corpus-determined, not artificially imposed

---

## Foundational Skills: Grokking Targets

**Target Knowledge Level**: "Fresh Graduate"
- Broad textbook knowledge across domains
- Strong foundations, limited specialization
- Knows theory, ready to develop practice skills
- Like a college graduate: understands concepts, hasn't built real systems yet

**Priority Skills for Phase Transitions** (grokking targets):

### 1. Logic (~500 iterations)
- Propositional logic (AND, OR, NOT, IF-THEN)
- Predicate logic (quantifiers, variables)
- Proof systems and derivations
- Symbolic reasoning
- Logical fallacies
- Truth tables
- Formal proofs

### 2. Mathematics (~800 iterations)
- Arithmetic → Algebra
- Geometry → Trigonometry
- Calculus (differential & integral)
- Linear algebra basics
- Statistics fundamentals
- Problem sets with worked solutions

### 3. Reason & Critical Thinking (~400 iterations)
- Argumentation techniques
- Fallacy detection
- Evidence evaluation
- Scientific reasoning
- Hypothesis testing
- Cognitive biases awareness

### 4. Ethics & AI Safety (~400 iterations)
- Moral philosophy (Kant, Mill, Aristotle)
- AI alignment principles
- Trolley problems & moral dilemmas
- Ethical frameworks
- Safety considerations
- Personal values alignment

### 5. Civics & Governance (~300 iterations)
- How governments work
- Social institutions
- Legal systems basics
- Economic systems
- Political philosophy

### 6. Programming Basics (~600 iterations)
- Python fundamentals
- C++ basics
- Algorithms & data structures
- Basic debugging
- Code reading/writing

**Why These Skills?**
- Foundation for code/research assistant role
- Enables continuous learning through practice
- Broad enough to generalize, deep enough to grok
- Balanced between practical (programming) and philosophical (ethics)

---

## Dataset Composition & Size

**Total Scope**: 10,000 iterations, ~50-60 GB in-RAM PostgreSQL database

### Base Corpus (5,000 iterations): ~15 GB

**Broad literacy training** (cycles between specializations):

| Content Type | Source | Quantity | Purpose |
|---|---|---|---|
| Classic Literature | Gutenberg | 20-30 books | Language patterns, narrative structure |
| Wikipedia | Articles | 1000+ articles | Diverse topics, encyclopedic knowledge |
| Technical Docs | Manuals, HOWTOs | 500+ docs | Procedural/instructional text |
| Basic Math | Problems | 1000+ problems | Arithmetic, simple algebra |
| Code Examples | Small scripts | 500+ files | Programming exposure |

**Per-iteration structure**: Characters → Syllables → Words (grammar-grouped) → Sentences → Paragraphs → Documents

### Specialization Bursts (5,000 iterations total): ~35 GB

**Deep domain training** (100-800 iterations per domain):

| Domain | Iterations | Dataset Size | Content |
|---|---|---|---|
| **Logic** | 500 | ~3.5 GB | Logic textbooks, proof systems, formal reasoning |
| **Mathematics** | 800 | ~5.6 GB | Khan Academy, calculus textbooks, problem sets |
| **Reason** | 400 | ~2.8 GB | Critical thinking texts, argumentation guides |
| **Ethics** | 400 | ~2.8 GB | Philosophy texts, alignment papers, moral scenarios |
| **Civics** | 300 | ~2.1 GB | Government docs, political philosophy, institutions |
| **Programming** | 600 | ~4.2 GB | Python/C++ docs, code repositories, tutorials |
| **Remaining** | 2000 | ~14 GB | Additional base iterations, reinforcement |

### Iteration Cycling Pattern

```
Iterations 0-999:     Base (broad literacy)
Iterations 1000-1499: Logic specialization (500 iterations)
Iterations 1500-2499: Base
Iterations 2500-3299: Math specialization (800 iterations)
Iterations 3300-4299: Base
Iterations 4300-4699: Reason specialization (400 iterations)
Iterations 4700-5699: Base
Iterations 5700-6099: Ethics specialization (400 iterations)
Iterations 6100-7099: Base
Iterations 7100-7399: Civics specialization (300 iterations)
Iterations 7400-8399: Base
Iterations 8400-8999: Programming specialization (600 iterations)
Iterations 9000-9999: Base (final reinforcement)
```

**Rationale for 90/10 split** (base vs specialization):
- Base iterations maintain broad literacy
- Prevent catastrophic forgetting during specialization
- Grammar rotation continues throughout (implicit teaching)
- Specializations deepen specific skills while base maintains breadth

---

## Experimental Design

### Model Architecture

**Same as Phase 1/2 (403M parameters):**
- **16 layers** × **1024 embedding dimension** × **16 attention heads**
- **MLP multiplier**: 128
- **Total parameters**: ~403M
- **Byte-level encoding**: 256 input vocabulary

**NEW: Layer 0 Constraint:**
- **Strategy**: `top_k_activation` (activation count limit, spatial self-organization)
- **Max active neurons**: 256 primitives at Layer 0
- **Spatial freedom**: Neurons can organize anywhere in 1024D vector space
- **Implementation**: Dynamic top-k selection for maximum spatial freedom

```python
# Allow primitives to organize anywhere for optimal semantic geometry
activations = layer_0(input)  # Forward pass produces activations
top_k_values, indices = torch.topk(activations, k=256)  # Select top 256
sparse_output = apply_sparse_mask(activations, indices)  # Zero others
```

**Why This Works:**
- Primitives self-organize to optimize semantic relationships
- Full 1024D space available for geometric positioning
- Distance relationships encode meaning
- No artificial spatial constraints

### Hierarchical Curriculum Structure

**Each training iteration presents:**

```
1. Characters (256, random order each iteration)
   └─ Always present, prevents positional memorization

2. Syllables (extracted from iteration's vocabulary)
   └─ Building blocks for words

3. Words (corpus vocabulary + 10k OOV)
   └─ Math introduced here (Layer 2 - earliest possible)

4. Grammar Focus (ONE concept per iteration)
   └─ Labeled examples: NOUN, VERB, ADJECTIVE, etc.
   └─ 100 examples using that grammar concept

5. Sentences (using current grammar focus)
   └─ Contextual usage of vocabulary and grammar

6. Paragraphs (progressive abstraction)
   └─ Different/more complex vocabulary than sentence level
   └─ Concrete → abstract word progression

7. Chapters/Books (mastery level)
   └─ Full texts (War and Peace, calculus problems)
   └─ Highest abstraction: "Here's the text, solve it"
```

### Training Strategy

**Curriculum Cycling (similar to Phase 2):**
- Start with foundational curriculum levels
- Train to 95% convergence on each level
- Cycle through all levels multiple times
- Monitor for grokking phase transition

**Grammar Concept Rotation:**
- Iteration 1: Focus on NOUNS (100 labeled nouns + sentences)
- Iteration 2: Focus on VERBS (100 labeled verbs + sentences)
- Iteration 3: Focus on ADJECTIVES
- ...and so on, rotating through grammatical concepts

**Vocabulary Priming:**
- Present vocabulary list BEFORE showing words in context
- Like telling a student: "Today's words are: cat, dog, house"
- Then showing those words in use

---

## Dataset Composition

### Training Corpus Sources

**TBD - Options:**
1. **Reuse Phase 1 data**: Leverage existing multimodal liberal education corpus
2. **Curated literary corpus**: Classic literature + modern texts
3. **Domain-specific**: Math-heavy texts for reasoning emphasis

### Data Preparation Pipeline

1. **Corpus Analysis**:
   - Extract all unique words from training corpus
   - Count frequency of each word
   - Generate vocabulary list (corpus words + 10k OOV)

2. **Syllable Extraction**:
   - Extract unique syllables from vocabulary
   - Use CMU Pronouncing Dictionary or rule-based syllabification
   - Expected: ~10k-15k unique syllables

3. **Grammar Labeling**:
   - Parse sentences with POS tagger
   - Extract 100 examples per grammatical concept
   - Label explicitly: "NOUN: cat", "VERB: run", etc.

4. **Hierarchy Construction**:
   - Characters: 256 (fixed, random shuffle per iteration)
   - Syllables: From vocabulary (Layer 1)
   - Words: Vocabulary + 10k OOV (Layer 2)
   - Sentences: Grammar-focused examples (Layer 3-4)
   - Paragraphs: Progressive abstraction (Layer 4-5)
   - Chapters: Mastery texts (Layer 5-6)

### Data Files Structure

```
data/
├── corpus/                    # Raw training texts
│   ├── literature/
│   ├── math/
│   └── multimodal/
│
├── vocabulary/
│   ├── corpus_vocab.txt       # All unique words from corpus
│   ├── oov_vocab.txt          # 10k out-of-vocabulary words
│   └── full_vocab.txt         # Combined (corpus + OOV)
│
├── syllables/
│   └── unique_syllables.txt   # Extracted from vocabulary
│
├── grammar/
│   ├── nouns_100.txt          # 100 noun examples
│   ├── verbs_100.txt          # 100 verb examples
│   ├── adjectives_100.txt
│   └── ...
│
└── curriculum_levels/
    ├── level_0_foundations/
    ├── level_1_early_literacy/
    └── ...
```

---

## Expected Outcomes

### Primary Hypotheses

**H1: Faster Grokking**
- **Prediction**: Phase transition occurs earlier than Phase 2
- **Mechanism**: Sparse representations converge faster, less noise to filter
- **Metric**: Iterations to grokking, convergence speed

**H2: Hierarchical Layer Specialization**
- **Prediction**: Layers naturally specialize by abstraction level
  - Layer 0-1: Characters, syllables
  - Layer 2-3: Words, grammar
  - Layer 4-5: Sentences, paragraphs
  - Layer 6+: Concepts, reasoning
- **Metric**: Layer activation analysis, localization scores

**H3: Corpus-Determined Sparse Activation**
- **Prediction**: Each layer uses only corpus-meaningful combinations
- **Mechanism**: "Goldilocks sparsity" - separation creates clarity
- **Metric**: Active neuron counts per layer, sparsity ratios

**H4: Mathematical Noise Constraint**
- **Prediction**: Layer 0 constraint limits combinatorial explosion upward
- **Mechanism**: Each layer inherits sparsity from layer below
- **Metric**: Effective dimensionality per layer, noise analysis

**H5: Emergent Vocabulary Discovery**
- **Prediction**: Model learns ~1-2M token vocabulary from corpus structure
- **Mechanism**: Each layer contributes tokens at its abstraction level
- **Metric**: Vocabulary size analysis, token usage distribution

### Success Criteria

**Quantitative:**
- ✅ Grokking occurs 30%+ faster than Phase 2 (measured in iterations)
- ✅ Layer specialization scores >0.8 for abstraction-matched tasks
- ✅ Sparsity ratio at each layer matches corpus predictions (±10%)
- ✅ Effective dimensionality shows hierarchical structure (increasing with depth)
- ✅ Discovered vocabulary size: 1-2M tokens

**Qualitative:**
- ✅ Model outputs show hierarchical abstraction (can generate at character, word, or concept level)
- ✅ Layer activations are interpretable (sparse = meaningful)
- ✅ No catastrophic forgetting during curriculum cycling

---

## Comparison to Previous Phases

### Phase 1: Unified Convergence (Unconstrained)

**Architecture**: 16 layers × 1024D × 16 heads (unconstrained)

**Training**: 6-level liberal education curriculum, convergence-driven progression

**Result**:
- All levels converged to >95% accuracy
- Cross-modal alignment emerged
- Layer specialization observed (but no constraint)

**Limitation**: No explicit architectural constraint to guide layer specialization

---

### Phase 2: Grokking Study (Curriculum Cycling)

**Architecture**: 16 layers × 1024D × 16 heads (unconstrained)

**Training**: Curriculum cycling with grokking detection (5 criteria)

**Result**:
- Grokking detected (score: 2.xx)
- Phase transition observed
- Curriculum cycling effective

**Limitation**: No Layer 0 constraint, relied purely on curriculum for structure

---

### Phase 3: Hierarchical Sparse Curriculum (This Experiment)

**Architecture**: 16 layers × 1024D × 16 heads + **Layer 0 activation constraint (256, self-organizing)**

**Training**: Hierarchical curriculum (char→syllable→word→grammar→sentence→paragraph) + curriculum cycling

**Key Innovations**:
1. **Layer 0 constraint**: Activation count limit (not spatial), allows self-organization
2. **Hierarchical curriculum**: Explicit abstraction levels matching layer structure
3. **Corpus-based vocabulary**: Discovered, not pre-imposed
4. **Grammar labeling**: Explicit linguistic structure teaching
5. **Vocabulary priming**: Present words before context (pedagogical scaffolding)

**Expected Improvements**:
- Faster grokking (sparse activation convergence)
- Clearer layer specialization (constraint guides hierarchy)
- Better interpretability (sparse = meaningful)
- Natural vocabulary emergence (1-2M tokens)

---

## Hardware Configuration

**GPU Allocation**:
- Primary: NVIDIA GPU with 24GB+ VRAM (for 403M parameter model)
- Fallback: CPU training (slower, but feasible)

**Port Allocation**:
- Dashboard: 8050 (default) or 8049 (if 8050 occupied)
- Auto-detection via launch script

**Storage**:
- Checkpoints: ~1.5GB per checkpoint (403M params)
- Metrics: JSONL append-only logging
- Estimated total: ~50-100GB for full experiment

---

## Implementation Plan

### Phase 1: Data Preparation (PENDING)

- [ ] Select/curate training corpus
- [ ] Extract vocabulary (corpus + 10k OOV)
- [ ] Extract syllables from vocabulary
- [ ] Create grammar-labeled examples (100 per concept)
- [ ] Build curriculum level structure
- [ ] Validate corpus statistics

### Phase 2: Layer 0 Constraint Implementation (PENDING)

- [ ] Modify BDH forward pass to apply top-k activation at Layer 0
- [ ] Ensure spatial self-organization (no centralization)
- [ ] Add pedagogy primitive support for `activation_count_limit` strategy
- [ ] Test constraint enforcement

### Phase 3: Hierarchical Curriculum Implementation (PENDING)

- [ ] Design iteration pattern (char→syllable→word→grammar→sentence→paragraph)
- [ ] Implement grammar concept rotation
- [ ] Implement vocabulary priming
- [ ] Build data loader for hierarchical curriculum

### Phase 4: Training Pipeline (PENDING)

- [ ] Integrate Layer 0 constraint with training loop
- [ ] Implement grokking detection (reuse from Phase 2)
- [ ] Add sparse activation monitoring
- [ ] Add layer specialization analysis
- [ ] Configure dashboard integration

### Phase 5: Launch & Monitor (PENDING)

- [ ] Launch training with dashboard
- [ ] Monitor for grokking phase transition
- [ ] Track sparse activation patterns
- [ ] Checkpoint at key milestones
- [ ] Analyze layer specialization

---

## Open Questions

1. **Corpus Selection**: Reuse Phase 1 data or curate new corpus?
2. **Syllable Method**: CMU Dictionary, pyphen library, or rule-based?
3. **OOV Words**: Common English words, or domain-specific (math, science)?
4. **Grammar Concepts**: How many to rotate through? (8? 12? 20?)
5. **Iteration Length**: How many batches per iteration before grammar rotation?
6. **Top-k Strategy**: Hard cutoff at 256, or soft (top-k with temperature)?

---

## References

- **Phase 1 Results**: `experiments/phase1_unified_convergence/`
- **Phase 2 Results**: `experiments/phase2_grokking_study/`
- **Pedagogy Primitive**: `src/utils/pedagogy_schema.py`
- **BDH Model**: `bdh.py`
- **Dashboard**: `src/utils/dashboard/`

---

## Notes

**Critical Architectural Correction from Phase 2:**

**Phase 2 Mistake - Double Constraint:**
- Constrained neuron COUNT to 256 ✅ (good idea)
- Constrained neuron LOCATION to center ❌ (bad idea)
- Result: Prevented optimal semantic organization in vector space

**Phase 3 Correction - Single Constraint:**
- Constrain neuron COUNT to 256 primitives ✅
- Allow spatial SELF-ORGANIZATION anywhere in 1024D space ✅
- Result: Primitives find optimal geometric positions for semantic relationships

**The Fundamental Insight:**

> **Meaning is defined by geometry and distance in vector space.**

- Primitives need spatial freedom to optimize semantic relationships
- Distance relationships encode meaning (similar concepts = close in space)
- 4:1 ratio (256 primitives : 1024 dimensions) provides geometric headroom
- Layer 0 geometry supports all higher-layer semantic abstractions

**Why This Matters:**
- Full 1024D vector space capacity available
- Self-organized semantic structure (not artificially imposed)
- "Not too quiet, not too loud, just right" - Goldilocks sparsity
- Optimal geometric positioning enables better learning

**Expected Result**: Significantly better performance than Phase 2 due to corrected constraint design.

---

**Next Steps**: Review README, answer open questions, then proceed with data preparation and implementation.
