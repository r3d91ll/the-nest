# Dataset Enrichment Plan: College-Graduate Semantic Richness

**Date:** November 1, 2025
**Status:** Phase 1 preparation for next training run
**Goal:** Enrich semantic text space to college-graduate level, stress-test upper layer density

---

## Research Agenda (Multi-Phase)

### Phase 1: Semantic Enrichment (IMMEDIATE)
- **Remove:** ARC (390K) - visual contamination
- **Expand:** Gutenberg literature/philosophy (2.9M → 25-30M)
- **Add:** Wikipedia college-level content (512B → 30-50M)
- **Target:** College-graduate level semantic richness in pure text domains
- **Test:** Upper layer density management under increased semantic load

### Phase 2: Cross-Lingual Density (FUTURE)
- Add Spanish language data
- Test cross-lingual primitive formation
- Measure density at language boundaries

### Phase 3: Multimodal Density (FUTURE)
- Add image, audio, video modalities
- Test cross-modal pathway multiplication
- Ultimate stress test of upper layer density management

---

## Current Dataset Landscape

### Available Datasets (Sorted by Size)

```
VALIDATION ONLY:
  hellaswag:     8.7M  (common sense - validation benchmark)
  mmlu:          6.8M  (general knowledge - validation benchmark)
  winogrande:    121K  (pronoun resolution - validation benchmark)
  humaneval:     118K  (code generation - validation benchmark)

TRAINING DATASETS (CURRENT):
  ethics:        6.3M  ✓ Moral reasoning (text-only)
  gsm8k:         4.4M  ✓ Math word problems (text-only)
  gsm8k_balanced:3.8M  ✓ Balanced subset
  gutenberg:     2.9M  ✓ Literature (581K train, 2.3M test)
  MATH:          2.1M  ✓ Competition math (text-only)
  arc:           390K  ✗ VISUAL grid puzzles ← REMOVE
  folio:         314K  ✓ First-order logic (text-only)
  mbpp:          294K  ✓ Code problems (text-only)
  logic_reasoning: 150K ✓ Syllogisms (text-only)
  prontoqa:      46K   ✓ Logic proofs (text-only)
  lsat:          30K   ✓ Analytical reasoning (text-only)
  wikipedia:     512B  ✗ EMPTY ← POPULATE
```

**Current total (text-only, excluding ARC):** ~18.6M
**Target after enrichment:** ~80-100M

---

## Phase 1: Semantic Enrichment Strategy

### Target Composition

```python
ENRICHED_DOMAINS_TEXT_ONLY = [
    # Mathematical reasoning (keep current)
    'MATH',                    # 2.1M - Competition mathematics
    'gsm8k',                   # 4.4M - Full word problems

    # Logical reasoning (keep current)
    'logic_reasoning',         # 150K - Syllogisms
    'folio',                   # 314K - First-order logic
    'prontoqa',                # 46K  - Logic proofs
    'lsat',                    # 30K  - Analytical reasoning

    # Programming (keep current)
    'mbpp',                    # 294K - Code algorithms

    # Ethics/Philosophy (keep + expand)
    'ethics',                  # 6.3M - Moral reasoning

    # Literature/Humanities (EXPAND SIGNIFICANTLY)
    'gutenberg_expanded',      # TARGET: 25-30M ← expand from 2.9M

    # Sciences/Academia (NEW - MAJOR ADDITION)
    'wikipedia_college',       # TARGET: 30-50M ← build from scratch
]

TOTAL TARGET: ~80-100M processed text
```

---

## Gutenberg Expansion Plan

### Current State
- **Size:** 2.9M (581K train, 2.3M test)
- **Content:** Classic literature (Tom Sawyer, Origin of Species, Frankenstein, etc.)
- **Format:** Structured with problem delimiters

### Expansion Target
- **Target Size:** 25-30M (10× expansion)
- **Target Count:** ~200-300 books

### Content Categories

#### 1. Classic Literature (40%)
**Target:** ~10-12M

Current coverage appears good (Twain, Darwin, Shelley), expand with:
- **American:** Melville, Hawthorne, Poe, Whitman, Dickinson, James
- **British:** Austen, Dickens, Eliot, Hardy, Wilde, Woolf
- **European:** Tolstoy, Dostoevsky, Flaubert, Kafka, Mann
- **Global:** García Márquez, Borges, Mishima, Achebe

#### 2. Philosophy (30%)
**Target:** ~7.5-9M

College-level philosophical texts:
- **Ancient:** Plato (Republic, Symposium), Aristotle (Ethics, Metaphysics)
- **Early Modern:** Descartes, Spinoza, Leibniz, Hume, Kant
- **19th Century:** Hegel, Schopenhauer, Kierkegaard, Nietzsche, Mill
- **20th Century:** Russell, Wittgenstein, Heidegger, Sartre, Quine, Rawls
- **Contemporary:** Searle, Dennett, Nagel, Chalmers

#### 3. Sciences (20%)
**Target:** ~5-6M

Scientific texts and popularizations:
- **Physics:** Einstein, Feynman, Hawking, Greene
- **Biology:** Darwin (more works), Dawkins, Gould
- **Mathematics:** Hardy, Pólya, Stewart
- **Computer Science:** Knuth, Dijkstra, Turing

#### 4. History & Social Sciences (10%)
**Target:** ~2.5-3M

- **History:** Gibbon, Thucydides, Herodotus
- **Economics:** Smith, Marx, Keynes
- **Political Theory:** Hobbes, Locke, Rousseau, Tocqueville

### Implementation

**Data Sources:**
- Project Gutenberg (gutenberg.org) - 70,000+ public domain books
- Focus on English language works
- Post-1923 works require copyright check

**Processing:**
1. Download raw texts (UTF-8)
2. Remove Gutenberg headers/footers
3. Chunk into problems (maintain current format structure)
4. Deduplicate at paragraph level
5. Create 20/80 train/test split

**Storage:**
- Raw downloads: ~50-60M
- Processed (deduplicated): ~25-30M
- Format: UTF-8 text with problem delimiters

---

## Wikipedia College-Level Expansion Plan

### Current State
- **Size:** 512 bytes (essentially empty directory)
- **Content:** None

### Expansion Target
- **Target Size:** 30-50M processed text
- **Target Articles:** ~10,000-15,000 college-level articles

### Content Categories

#### 1. Advanced Mathematics (25%)
**Target:** ~7.5-12.5M

- **Pure Math:** Real analysis, complex analysis, abstract algebra, topology, category theory
- **Applied Math:** Differential equations, numerical analysis, optimization
- **Discrete Math:** Graph theory, combinatorics, number theory
- **Logic:** Set theory, model theory, proof theory

**Example topics:**
- Riemann hypothesis
- Gödel's incompleteness theorems
- Banach spaces
- Galois theory
- Homology theory

#### 2. Physics (20%)
**Target:** ~6-10M

- **Classical:** Lagrangian mechanics, Hamiltonian mechanics, electromagnetic theory
- **Quantum:** Quantum field theory, quantum chromodynamics, quantum information
- **Relativity:** General relativity, cosmology, black holes
- **Particle:** Standard model, Higgs mechanism, supersymmetry
- **Statistical:** Thermodynamics, statistical mechanics, critical phenomena

**Example topics:**
- Schrödinger equation
- Maxwell's equations
- Einstein field equations
- Feynman diagrams
- Quantum entanglement

#### 3. Computer Science (20%)
**Target:** ~6-10M

- **Theory:** Computational complexity, automata theory, formal languages
- **Algorithms:** Graph algorithms, dynamic programming, approximation algorithms
- **Systems:** Operating systems, distributed systems, databases
- **AI/ML:** Machine learning, neural networks, natural language processing
- **Crypto:** Cryptography, information theory, coding theory

**Example topics:**
- P vs NP problem
- Turing machines
- Lambda calculus
- Dijkstra's algorithm
- Backpropagation

#### 4. Philosophy (15%)
**Target:** ~4.5-7.5M

- **Epistemology:** Knowledge, justification, skepticism
- **Metaphysics:** Ontology, causation, free will, time
- **Ethics:** Utilitarianism, deontology, virtue ethics
- **Logic:** Modal logic, philosophical logic
- **Mind:** Consciousness, intentionality, qualia

**Example topics:**
- Gettier problem
- Chinese room argument
- Ship of Theseus
- Trolley problem
- Hard problem of consciousness

#### 5. Life Sciences (10%)
**Target:** ~3-5M

- **Molecular Biology:** DNA replication, transcription, translation, gene regulation
- **Evolution:** Natural selection, population genetics, phylogenetics
- **Neuroscience:** Neural networks (biological), synaptic plasticity, consciousness
- **Ecology:** Population dynamics, ecosystem ecology, conservation

**Example topics:**
- Central dogma of molecular biology
- Hardy-Weinberg equilibrium
- Action potential
- Krebs cycle
- Evolutionary game theory

#### 6. Social Sciences (10%)
**Target:** ~3-5M

- **Economics:** Game theory, general equilibrium, behavioral economics
- **Psychology:** Cognitive psychology, developmental psychology, social psychology
- **Linguistics:** Syntax, semantics, pragmatics, phonology
- **Sociology:** Social theory, methodology

**Example topics:**
- Nash equilibrium
- Prisoner's dilemma
- Chomsky hierarchy
- Sapir-Whorf hypothesis
- Weber's bureaucracy

### Implementation

**Data Sources:**
- Wikipedia API (en.wikipedia.org)
- Focus on "Good Article" and "Featured Article" status when possible
- College-level depth (not introductory)

**Selection Criteria:**
1. Technical depth (equations, formal definitions, proofs)
2. Length > 5,000 words (substantial content)
3. High reference count (well-sourced)
4. Recent update (active maintenance)
5. Complexity score > threshold (readability metrics)

**Processing:**
1. Download via Wikipedia API (UTF-8)
2. Extract main article text (remove infoboxes, navigation)
3. Preserve section structure
4. Keep mathematical notation (LaTeX → Unicode where possible)
5. Chunk into problems (by section or paragraph)
6. Deduplicate at sentence level
7. Create 20/80 train/test split

**Quality Control:**
- Exclude stub articles
- Exclude disambiguation pages
- Exclude lists/indexes
- Verify technical content density
- Manual review of sample (100 articles)

**Storage:**
- Raw downloads: ~100-150M
- Processed (cleaned, deduplicated): ~30-50M
- Format: UTF-8 text with problem delimiters

---

## Processing Pipeline

### Unified Data Preparation Script

**Location:** `data/scripts/prepare_enriched_dataset.py`

**Features:**
1. **Gutenberg Downloader:**
   - Query Project Gutenberg API
   - Filter by category and language
   - Download and cache raw texts
   - Remove boilerplate (headers/footers)

2. **Wikipedia Scraper:**
   - Query Wikipedia API by category
   - Filter by quality indicators
   - Download article content
   - Clean and extract main text

3. **Unified Processor:**
   - Deduplicate at paragraph/sentence level
   - Convert to problem format
   - UTF-8 encoding validation
   - Train/test splitting
   - Generate statistics

4. **Quality Validation:**
   - Check semantic richness (vocabulary size)
   - Verify problem structure
   - Detect duplicates
   - Generate sample report

### Usage

```bash
cd /home/todd/olympus/models/BDH/experiments/reasoning_engine/data/scripts

# Download Gutenberg expansion
python prepare_enriched_dataset.py \
  --source gutenberg \
  --categories philosophy,literature,science \
  --target-size 25M \
  --output ../processed/gutenberg_expanded

# Download Wikipedia college-level
python prepare_enriched_dataset.py \
  --source wikipedia \
  --categories mathematics,physics,cs,philosophy \
  --min-length 5000 \
  --quality-threshold high \
  --target-size 40M \
  --output ../processed/wikipedia_college

# Validate and generate statistics
python prepare_enriched_dataset.py \
  --validate ../processed/gutenberg_expanded \
  --validate ../processed/wikipedia_college
```

---

## Expected Impact on Model

### Layer 0 Primitives (Cleaned Baseline)

**Current (with ARC contamination):**
- 60 primitives (inflated by visual patterns)

**Expected (text-only, current size ~18M):**
- ~40-50 primitives (pure semantic text)

**Expected (enriched ~80-100M):**
- ~45-55 primitives (richer vocabulary, more semantic diversity)
- **Hypothesis:** Layer 0 should remain relatively stable (base semantic units)

### Upper Layer Primitives (Target of Experiment)

**Current (6-layer, 18M dataset):**
```
Layer 0:  60 primitives (contaminated)
Layer 1: 129 primitives
Layer 2: 158 primitives
Layer 3: 171 primitives
Layer 4: 176 primitives
Layer 5: 175 primitives
```

**Expected (6-layer, 80-100M enriched dataset):**
```
Layer 0:  ~45-55  primitives (cleaned, stable)
Layer 1: ~130-150 primitives (slight increase - richer concepts)
Layer 2: ~160-180 primitives (moderate increase)
Layer 3: ~180-220 primitives (significant increase)
Layer 4: ~200-240 primitives (significant increase)
Layer 5: ~220-260 primitives (STRESS TEST - approaching capacity!)
```

**Critical Test:** Does Layer 5 approach/exceed 256 neuron capacity?
- If primitives < 256: Density well-managed ✓
- If primitives → 256: Approaching capacity limit ⚠️
- If primitives > 256: Overcrowding confirmed! Need wider architecture ✗

### Density Metrics

**Current (6-layer, 18M dataset):**
- Activation density: 100% at all layers (stable)
- Effective rank (entropy): 121.6 → 204.9 (1.68× growth)
- Interpretation: More sophisticated, not crowded

**Expected (6-layer, 80-100M enriched):**
- Activation density: Monitor for increases at L4/L5
- Effective rank: Expected >2.0× growth (121.6 → 250+)
- **Critical metric:** Does L5 effective rank exceed 256? (over-capacity indicator)

---

## Implementation Timeline

### Phase 1: Data Preparation (2-3 days)

**Day 1: Script Development**
- Write `prepare_enriched_dataset.py`
- Implement Gutenberg downloader
- Implement Wikipedia scraper
- Add processing pipeline
- Add validation tools

**Day 2: Gutenberg Expansion**
- Download ~200-300 books
- Process and deduplicate
- Validate quality
- Target: 25-30M processed text

**Day 3: Wikipedia College-Level**
- Download ~10,000-15,000 articles
- Process and clean
- Validate technical depth
- Target: 30-50M processed text

### Phase 2: Dataset Integration (1 day)

**Update `balanced_dataloader.py`:**
```python
ENRICHED_DOMAINS_TEXT_ONLY = [
    'MATH',                    # 2.1M
    'gsm8k',                   # 4.4M
    'logic_reasoning',         # 150K
    'folio',                   # 314K
    'prontoqa',                # 46K
    'lsat',                    # 30K
    'mbpp',                    # 294K
    'ethics',                  # 6.3M
    'gutenberg_expanded',      # 25-30M ← NEW
    'wikipedia_college',       # 30-50M ← NEW
]

# Total: ~80-100M (5-6× expansion from current)
```

**Test data loading:**
- Verify all domains load correctly
- Check problem format consistency
- Validate train/test splits
- Measure loading time and memory usage

### Phase 3: Training Run (4-6 hours)

**Same architecture as current:**
- 6 layers × 256 neurons
- Same training configuration
- 5,000 iterations
- Checkpoints every 500 iterations

**Expected behavior:**
- Similar training dynamics
- Test upper layer primitive growth
- Measure density at each checkpoint

### Phase 4: Analysis (1 day)

**Re-run all analyses:**
1. Primitive count analysis (`analyze_primitives.py`)
   - Measure L0-L5 primitive counts
   - Compare to current (contaminated) baseline
   - Look for L5 approaching capacity

2. Activation density analysis (`analyze_connection_density.py`)
   - Measure effective rank growth
   - Check for density increase at upper layers
   - Test overcrowding hypothesis

3. Validation suite
   - Benchmark performance
   - Compare to current model
   - Test generalization

**Documentation:**
- Update findings in markdown reports
- Generate visualizations
- Prepare for next phase decisions

---

## Success Criteria (Phase 1)

### Data Quality
- ✓ Gutenberg: 25-30M processed text, 200-300 books
- ✓ Wikipedia: 30-50M processed text, 10k-15k articles
- ✓ Total: 80-100M processed text
- ✓ All text-only (no visual contamination)
- ✓ College-graduate level semantic richness
- ✓ UTF-8 encoding, deduplicated, proper splits

### Model Behavior
- ✓ Training completes successfully (5k iterations)
- ✓ Comparable loss/accuracy to current baseline
- ✓ Upper layer primitives increase measurably

### Critical Measurements
- **Layer 0 primitives:** Expected 40-55 (validate contamination removal)
- **Layer 5 primitives:** Expected 220-260 (test capacity stress)
- **Effective rank (L5):** Expected >250 (approaching capacity)
- **Density growth:** Monitor for increases at upper layers

### Hypothesis Testing
- Does semantic enrichment increase upper layer primitives? (Expected: YES)
- Does L5 approach 256 neuron capacity? (Test: may approach limit)
- Is density well-managed or showing stress? (Measure: effective rank, sparsity)

---

## Future Phases (After Phase 1 Complete)

### Phase 2: Cross-Lingual Expansion
**Add:** Spanish language datasets
- Spanish Wikipedia (college-level)
- Spanish literature (Cervantes, García Márquez, etc.)
- Spanish technical texts

**Test:** Cross-lingual primitive formation
- Do languages share L0 primitives?
- How does bilingualism affect upper layer density?
- Measure semantic overlap vs. independence

### Phase 3: Multimodal Expansion
**Add:** Image, audio, video modalities
- Image: COCO, ImageNet descriptions
- Audio: Speech transcripts, music theory
- Video: Action descriptions, scene understanding

**Test:** Cross-modal pathway multiplication
- Do modalities multiply primitives combinatorially?
- Can architecture manage cross-modal density?
- Ultimate stress test of upper layer capacity

---

## Storage Requirements

### Disk Space
- Raw downloads: ~150-200M
- Processed datasets: ~80-100M
- Checkpoints (9 × 80MB): ~720MB
- Analysis results: ~50MB
- **Total:** ~1-1.5GB

### Memory (Training)
- Model: ~25.3M params = ~100MB
- Dataset (on-demand loading): <1GB per batch
- Optimizer state: ~200MB
- **Total:** <2GB (easily fits current system)

### Time
- Data preparation: 2-3 days
- Training: 4-6 hours (5k iterations)
- Analysis: 3-4 hours (multiple runs)
- **Total:** ~4-5 days end-to-end

---

## Risk Mitigation

### Risk 1: Download Failures
- **Mitigation:** Implement retry logic, cache raw downloads
- **Fallback:** Use existing datasets, expand incrementally

### Risk 2: Quality Issues
- **Mitigation:** Validation step with manual review
- **Fallback:** Stricter filtering, curated subset

### Risk 3: Training OOM
- **Mitigation:** On-demand loading (already implemented)
- **Fallback:** Reduce batch size, segment datasets

### Risk 4: Overfitting to Domain
- **Mitigation:** Maintain balanced sampling across domains
- **Fallback:** Adjust domain weights in dataloader

---

## Next Steps

1. **Implement `prepare_enriched_dataset.py`** (script development)
2. **Download and process Gutenberg expansion** (25-30M)
3. **Download and process Wikipedia college-level** (30-50M)
4. **Update `balanced_dataloader.py`** with new domains
5. **Test data loading** and validate quality
6. **Launch training run** on enriched dataset
7. **Run analyses** (primitives, density, validation)
8. **Document findings** and plan Phase 2

---

**Status:** Ready to begin implementation
**Priority:** High - establishes clean baseline for all future experiments
**Blocking:** None - can start immediately
