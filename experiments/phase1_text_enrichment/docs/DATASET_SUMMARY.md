# Phase 1: Text-Only Enrichment Dataset - Final Composition

**Goal**: Train 16×1024 BDH (~71M parameters) on college-graduate semantic richness

**Target Size**: 110-120M tokens total

---

## Final Dataset Breakdown

### Training Corpus (~105M tokens)

**Benchmarks (30% splits, 4M tokens)**:
- MATH: 630K (competition mathematics)
- gsm8k: 1.3M (math word problems)
- ethics: 1.9M (moral reasoning)
- folio: 94K (first-order logic)
- mbpp: 88K (code algorithms)
- logic_reasoning: 45K (syllogisms)
- prontoqa: 14K (logic proofs)

**Project Gutenberg (~50M tokens)**:

*Philosophy (8M)*:
- Kant: Critique of Pure Reason
- Plato: The Republic
- Aristotle: Ethics
- Mill: On Liberty
- Russell: Problems of Philosophy
- Spinoza: Ethics
- Descartes: Discourse on Method

*Political/Law (3M)*:
- US Constitution + Bill of Rights
- Declaration of Independence
- Federalist Papers
- Common Law (Holmes)
- Magna Carta
- John Marshall and the Constitution

*Literature (15M)*:
- Complete Works of William Shakespeare
- Moby Dick (Melville)
- Tale of Two Cities (Dickens)
- Count of Monte Cristo (Dumas)
- Alice in Wonderland (Carroll)
- Beowulf

*Science (3M)*:
- Haeckel: Evolution of Man
- Darwin: Origin of Species
- Darwin: Descent of Man

*Mathematics - Gutenberg (8M)*:
- Euclid: Elements
- Newton: Principia Mathematica
- Whitehead & Russell: Principia Mathematica
- Boole: Laws of Thought
- Fourier: Analytical Theory of Heat

**Open Textbooks (~13M tokens)**:

*Calculus (4M)*:
- Gilbert Strang's Calculus (MIT OCW)

*Statistics (2M)*:
- OpenStax Introductory Statistics

*Computer Science (7M)*:
- Beej's Guide to C Programming (2-3M)
- NAND2Tetris: Elements of Computing Systems (3M)
- x86 Assembly Tutorial (Nayuki) (1M)

**Wikipedia (~40M tokens)**:
- Mathematics (10M): Calculus, algebra, topology, number theory, logic
- Physics (8M): Classical mechanics, QM, relativity, thermodynamics
- Computer Science (7M): Algorithms, complexity, theory, cryptography
- Philosophy (5M): Epistemology, ethics, metaphysics, logic
- Life Sciences (5M): Molecular biology, genetics, evolution, neuroscience
- Other (5M): Economics, linguistics, cognitive psychology

---

### Fine-tuning Corpus (~10M tokens)

**Benchmarks (70% splits)**:
- MATH: 1.47M
- gsm8k: 3.1M
- ethics: 4.4M
- folio: 220K
- mbpp: 206K
- logic_reasoning: 105K
- prontoqa: 32K

---

### Zero-Shot Validation (NEVER seen)

**Test Generalization**:
- **LSAT** (30K): Legal reasoning from Constitution/Federalist Papers
- **HellaSwag** (8.7M): Common sense reasoning
- **MMLU** (6.8M): General knowledge (57 subjects)
- **HumanEval** (118K): Code generation
- **WinoGrande** (121K): Pronoun resolution

---

## Expected Primitive Evolution

Based on baseline 6×256 results and semantic enrichment:

**Current (6×256, contaminated)**:
```
L0:  60 primitives (inflated by ARC visual)
L5: 175 primitives
Effective rank growth: 1.68×
```

**Expected (16×1024, text-only enriched)**:
```
L0:  40-55 primitives (cleaned semantic baseline)
L5: 600-800 primitives (STRESS TEST - will approach 1024 capacity!)
L15: 900-1000 primitives (near saturation)

Effective rank growth: 1.5-2.0× (controlled)
Density: Monitor for increases at upper layers
```

**Critical Test**: Does the 16-layer architecture cause density explosion at upper levels?

---

## Training Pipeline

**Step 1: Main Training** (to convergence, ~20-30k iterations):
- Architecture: 16×1024 BDH (~71M parameters)
- Dataset: 105M tokens (benchmarks 30% + Gutenberg + textbooks + Wikipedia)
- Expected training time: 2-3 days on GPU
- Checkpoints: Every 1000 iterations

**Step 2: Fine-tuning** (domain adaptation, ~5-10k iterations):
- Load best checkpoint from Step 1
- Dataset: 10M tokens (benchmarks 70% held-out)
- Learning rate: Lower (1e-4 vs 3e-4)
- Expected time: 6-12 hours

**Step 3: Analysis**:
- Primitive count analysis (PCA per layer)
- Activation density analysis (effective rank)
- Benchmark validation (zero-shot LSAT, HellaSwag, MMLU, etc.)

**Step 4: Comparison**:
- vs. baseline 6×256 model
- Measure primitive growth at each layer
- Validate density management

---

## Research Questions

1. **Primitive Distribution**: How many text-only primitives emerge at L0? (Expect 40-55)

2. **Semantic Richness**: Does college-level enrichment increase upper layer primitives? (Expect L15: 900-1000)

3. **Density Management**: Does 16-layer depth cause overcrowding? (Monitor effective rank growth)

4. **Capacity Utilization**: Does L15 saturate 1024-neuron capacity? (If yes, need wider architecture for Phase 2)

5. **Generalization**: Does LSAT performance validate legal reasoning transfer from Constitution/Federalist Papers?

---

## Data Download Plan

**Priority 1: Gutenberg** (Day 1-2):
- Use Project Gutenberg API
- Download ~70 books across all categories
- Clean Project Gutenberg headers/footers
- Extract plain text UTF-8

**Priority 2: Open Textbooks** (Day 2):
- Download PDFs from MIT OCW, OpenStax, Beej's, NAND2Tetris
- Convert PDF → plain text
- Clean formatting, extract main content

**Priority 3: Wikipedia** (Day 3-4):
- Use Wikipedia API
- Target ~15,000 articles across domains
- Extract article text (no tables, infoboxes)
- Clean wikimarkup

**Priority 4: Benchmark Splitting** (Day 4):
- Load existing benchmark datasets
- Deterministic 30/70 split (fixed random seed)
- Save train/finetune splits separately

**Priority 5: Dataset Combination** (Day 5):
- Merge all sources
- Deduplicate paragraphs
- Validate sizes, encoding, quality
- Create final training corpus

---

## Next Phase Preview

**Phase 2: Cross-Lingual Expansion**

After Phase 1 complete:
- Add Spanish datasets (equal size to English)
- Continue training from Phase 1 checkpoint
- **Critical measurement**: WHERE do Spanish primitives land?
  - New L0 primitives for Spanish-specific phonemes?
  - Shared L1-L15 for universal concepts?

**Phase 3: Multimodal**

After Phase 2:
- Add image/audio modalities
- Test cross-modal pathway multiplication
- Ultimate density stress test

---

**Status**: Ready to begin data download
**Estimated Timeline**: 5-7 days (download + processing + training + analysis)
**Next Steps**: Create Gutenberg download script

---

**Last Updated**: November 1, 2025
