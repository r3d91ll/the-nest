# Liberal Education Curriculum: A Developmental Training Dataset

**Experiment**: Validating that broad foundational education creates richer representations than narrow specialist training

**Version**: 2.0 - Complexity-Driven, All Modalities From Start

**Status**: Enriched foundations generated (2,103 samples), dataset construction in progress

**Hypothesis**: Training a neural network through a complete developmental curriculum (preschool → college) with ALL THREE MODALITIES (image, audio, text) present from iteration 0 will produce richer primitive representations and better cross-modal transfer than jumping directly to specialist training.

**KEY INNOVATION**: Don't introduce modalities sequentially - have image, audio, and text present from the start but vary COMPLEXITY instead. This prevents wasting compute "remaking connections" when new modalities are introduced.

---

## Table of Contents

1. [Why We Built This](#why-we-built-this)
2. [The Core Insight](#the-core-insight)
3. [How It Works](#how-it-works)
4. [Dataset Structure](#dataset-structure)
5. [Implementation Details](#implementation-details)
6. [Usage](#usage)
7. [Expected Results](#expected-results)

---

## Why We Built This

### The Problem with Specialist Training

Traditional language model training:
1. Jumps directly to complex adult-level text
2. Lacks sensory grounding (pure text, no vision/audio)
3. Missing fundamental building blocks (phonics, basic physics, visual reasoning)
4. Results in brittle abstractions built on weak foundations

### The Liberal Education Hypothesis

**Our claim**: A model trained through a complete developmental sequence (preschool → elementary → high school → college) will develop:

- **Richer sensory primitives** at lower layers (L0-L3)
- **Stronger abstract reasoning** at higher layers (L4-L15)
- **Better cross-modal transfer** (connections span modalities)
- **More robust representations** (grounded in multiple perspectives)

This mirrors the classical argument for liberal arts education: *breadth creates depth*.

---

## The Core Insights

### 1. All Three Modalities From Start

**Critical Realization**: Sequential modality introduction wastes compute "remaking connections."

**Solution**: Have **ALL THREE MODALITIES** (image, audio, text) present from iteration 0, but vary **COMPLEXITY** instead of which modalities are present.

**Structure**:
- Audio structured around phonemes/syllables from start → natural alignment with text
- Enables spoken language communication capability from foundations
- No "catch-up" phase needed when text introduced

### 2. The 60% Rule: Avoiding Pathway Lock-In

**Critical Discovery**: If you let convergence complete (100%) before advancing complexity levels, the neural pathways become **rigid** and resist forming new connections.

**Solution**: **Advance to the next complexity level at ~60% convergence** (not 100%).

#### Example

```
Phase 1: Image + Audio training
├─ Iteration 500: Image-Audio alignment = 0.20 (keep training)
├─ Iteration 1200: Image-Audio alignment = 0.35 (✓ 60% of max 0.65)
└─ → SWITCH! Introduce Text primitives now (pathways still plastic)

If we waited:
├─ Iteration 3000: Image-Audio alignment = 0.60 (too late!)
└─ → Text primitives struggle to integrate (pathways locked)
```

This is inspired by **critical periods in human development**: children learn languages easily (plastic), adults struggle (rigid pathways).

---

## How It Works

### Training Flow

```
Start Training
     ↓
[Level 0: Preschool]
Image + Audio ONLY
(No text - pure sensory grounding)
     ↓
Monitor convergence every 100 iterations
     ↓
Image-Audio L2 >0.30? YES → Advance to Level 1
                      NO  → Keep training
     ↓
[Level 1: Kindergarten]
Add TEXT primitives
(Letters, phonics, sight words)
     ↓
Text catches up to Image/Audio? YES → Advance to Level 2
                                NO  → Keep training
     ↓
[Level 2: Elementary]
Basic reasoning (ARC, physics, math)
     ↓
... continue through all 6 levels ...
     ↓
[Level 5: College]
Specialist mastery (philosophy, advanced code, etc.)
     ↓
Train to full convergence
```

### Convergence Monitoring

The training loop **actively monitors** cross-modal alignment:

```python
if iteration % 100 == 0:
    convergence = analyze_layer_convergence(model)

    if should_advance_level(convergence, current_level):
        print(f"✓ Advancing from {current_level} to {current_level + 1}")
        dataloader.advance_curriculum()
```

No fixed iteration counts - advancement is **convergence-driven**.

---

## Dataset Structure

### The Six Levels

#### Level 0: Foundations (Preschool equivalent, Ages 2-4)
**All Three Modalities, Simplest Complexity**

- **Modalities**: Image + Audio + **TEXT** (ALL THREE from iteration 0!)
- **Modality Mix**: 33% image, 33% audio, 34% text (balanced)
- **Target Tokens**: 300,000 (55% of total - heavily front-loaded)
- **Content**:
  - 447 object-sound-text triples: dog image + "dog" spoken + bark sound + TEXT:"dog"
  - 96 cause-effect sequences with all three modalities
  - Environmental soundscapes (ESC-50) with images and text labels
  - Categories: animals, vehicles, household, nature, food, body, actions, emotions, weather, tools

- **Example Sample**:
  ```
  [IMAGE:dog]
  <28×28 grayscale grid>
  [/IMAGE]

  [AUDIO_WORD:dog]
  <spectrogram of "dog" spoken>
  [/AUDIO_WORD]

  [TEXT]
  dog
  [/TEXT]

  [AUDIO_SOUND:dog]
  <spectrogram of dog barking>
  [/AUDIO_SOUND]

  [TEXT]
  bark
  [/TEXT]
  ```

- **Generated**: 543 enriched samples (vs 11 original - 50× increase)
- **Advancement**: All three modalities L2 >0.30, L3 >0.35 (~60% convergence)

---

#### Level 1: Early Literacy (Kindergarten equivalent, Ages 5-6)
**Word-Level Complexity**

- **Modalities**: Image + Audio + TEXT (ALL THREE, increasing complexity)
- **Modality Mix**: 33% image, 33% audio, 34% text (balanced)
- **Target Tokens**: 250,000
- **Content**:
  - 390 alphabet phonics: 26 letters × 15 examples (K + /k/ + "kick" + kick image)
  - 500 CVC words: c-a-t, d-o-g, r-u-n with images and audio
  - 660 sight word contexts: 220 Dolch words × 3 contexts each
  - Explicit phoneme-letter-text connections

- **Example Sample**:
  ```
  [IMAGE:letter_K]
  <grid of "K">
  [/IMAGE]

  [IMAGE:letter_k]
  <grid of "k">
  [/IMAGE]

  [AUDIO:phoneme_k]
  <spectrogram of /k/ sound>
  [/AUDIO]

  [TEXT]
  K k
  [/TEXT]

  [IMAGE:kick]
  <grid of kicking action>
  [/IMAGE]

  [AUDIO:word_kick]
  <spectrogram of "kick" spoken>
  [/AUDIO]

  [TEXT]
  kick
  [/TEXT]
  ```

- **Generated**: 1,560 enriched samples (vs 66 original - 24× increase)
- **Advancement**: Text catches up to image/audio, all three aligned L3 >0.40

---

#### Level 2: Elementary (Ages 6-10)
**Sentence-Level Complexity, Slight Text Bias**

- **Modalities**: Image + Audio + Text (ALL THREE)
- **Modality Mix**: 30% image, 30% audio, 40% text (shift toward text)
- **Target Tokens**: 200,000
- **Content** (Front-loaded!):
  - **ARC visual puzzles** (geometry, patterns, transformations)
  - **Basic physics**: gravity, momentum, cause-effect chains
  - **Simple math**: counting, addition, shapes, sequences
  - **Early readers**: Wizard of Oz, Alice in Wonderland, Peter Pan
  - Natural world: animals, plants, weather

- **Why front-load ARC/physics?**
  These provide **fundamental visual and causal reasoning primitives** that benefit all higher learning.

- **Advancement**: All modalities L3 >0.45, reasoning L4 >0.35

---

#### Level 3: Middle School (Ages 11-14)
**Structured Knowledge, Text Emphasis**

- **Modalities**: Image + Audio + Text (ALL THREE)
- **Modality Mix**: 20% image, 20% audio, 60% text (text becomes dominant)
- **Target Tokens**: 150,000
- **Content**:
  - Math: multiplication, fractions, geometry, word problems, intro algebra
  - Science: chemistry (atoms, molecules), biology (cells, ecosystems), earth science
  - Logic puzzles: sudoku, deduction, if-then reasoning
  - Complex ARC: multi-step transformations
  - Multi-paragraph reading comprehension
  - Intro programming: variables, loops, conditionals (Python pseudocode)

- **Advancement**: Abstract reasoning L5-L6 >0.40

---

#### Level 4: High School (Ages 15-18)
**Advanced Abstractions, Text-Heavy**

- **Modalities**: Image + Audio + Text (ALL THREE)
- **Modality Mix**: 10% image, 10% audio, 80% text (text-heavy with occasional context)
- **Target Tokens**: 75,000
- **Content**:
  - Advanced math: algebra, geometry proofs, trigonometry, calculus intro, statistics
  - Advanced science: physics (mechanics, electricity), chemistry (organic), biology (genetics)
  - Literature analysis: Shakespeare, poetry, classic novels
  - Programming: algorithms, data structures (from The Stack v2)
  - Complex reasoning: multi-step proofs, abstract problem-solving
  - Technical diagrams: engineering, scientific visualizations

- **Advancement**: Higher abstractions L7-L9 >0.45

---

#### Level 5: College (Ages 18-22)
**Specialist Mastery, Overwhelmingly Text**

- **Modalities**: Image + Audio + Text (ALL THREE)
- **Modality Mix**: 5% image, 5% audio, 90% text (like graduate documents with occasional illustrations)
- **Target Tokens**: 25,000
- **Content**:
  - **Philosophy**: Plato, Aristotle, Kant, Russell, Mill
  - **Classic literature**: Austen, Dickens, Joyce, Tolstoy, Melville
  - **Production code**: Python, JavaScript, C (The Stack v2, >10 stars)
  - **Real-world vision**: COCO train2017 (118k complex scenes + captions)
  - **Natural speech**: LibriSpeech (100 hours audiobooks + transcripts)
  - **Technical docs**: API docs, research papers (arXiv), manuals
  - **Abstract concepts**: ethics, metaphysics, theoretical physics

- **Completion**: Train to full convergence (no advancement)
  - All modalities L2-L15 >0.50
  - Text primitives L15 >600
  - Training loss plateau
  - Cross-modal stability maintained

---

## Implementation Details

### Dataset Composition

**Total**: ~1M tokens across all levels

| Level | Name | Tokens | Modality Mix | Generated | Sources |
|-------|------|--------|--------------|-----------|---------|
| 0 | Foundations | 300K | 33/33/34 | ✅ (543) | ESC-50, generated |
| 1 | Early Literacy | 250K | 33/33/34 | ✅ (1,560) | Generated (alphabet, phonics, sight words) |
| 2 | Elementary | 200K | 30/30/40 | ⏳ | ARC, generated (math/physics), Gutenberg children |
| 3 | Middle School | 150K | 20/20/60 | ⏳ | OpenStax, ARC eval, generated |
| 4 | High School | 75K | 10/10/80 | ⏳ | OpenStax, The Stack (filtered), COCO subset |
| 5 | College | 25K | 5/5/90 | ⏳ | Gutenberg (20 books), COCO (19GB), LibriSpeech (6GB) |

**Note**: Modality mix = Image/Audio/Text percentages. All three modalities present from Level 0, complexity increases progressively.

### Encoding Format

**All data as ARC-style UTF-8 text grids**:

- **Images**: 28×28 grayscale → quantized to 0-9
  ```
  5555666677778888
  5544556677778889
  4433445566778889
  ...
  ```

- **Audio**: Mel-spectrogram → 28×28 grid → quantized to 0-9
  ```
  0001234566777889
  0012345677788999
  0123456788899999
  ...
  ```

- **Text**: Direct UTF-8 bytes (natural representation)

### Files

```
phase1_text_enrichment/
├── data/
│   ├── LIBERAL_EDUCATION_CURRICULUM.json   # Full curriculum spec
│   ├── DOWNLOAD_MANIFEST.json              # Download sources
│   ├── downloads/                          # Raw downloads (excluded from git)
│   │   ├── gutenberg/                      # 20 books (14MB) ✅
│   │   ├── coco/                           # train2017.zip (19GB) ⏳
│   │   ├── librispeech/                    # train-clean-100.tar.gz (6GB) ⏳
│   │   └── esc50/                          # Environmental sounds (1.7GB) ✅
│   └── processed/
│       └── early_learning/                  # Generated materials ✅
│           ├── level_0_preschool_samples.txt
│           ├── level_1_alphabet_samples.txt
│           ├── level_1_sight_words.txt
│           ├── level_2_math_samples.txt
│           └── level_2_physics_samples.txt
│
├── code/
│   ├── generate_early_learning.py          # Generate Levels 0-2 ✅
│   ├── process_multimodal_data.py          # Extract + encode COCO/LibriSpeech ⏳
│   ├── adaptive_curriculum_dataloader.py   # Convergence-driven sampling (TODO)
│   └── train_liberal_education.py          # Training loop with monitoring (TODO)
│
├── docs/
│   ├── MULTIMODAL_CONVERGENCE_EXPERIMENT.md
│   └── STATUS.md
│
└── README.md                                # This file
```

---

## Usage

### 1. Generate Dataset

```bash
cd /home/todd/olympus/models/BDH/experiments/phase1_text_enrichment

# Generate early learning materials (Levels 0-2)
source ../../venv/bin/activate
python code/generate_early_learning.py

# Extract and process downloaded datasets (Levels 3-5)
python code/process_multimodal_data.py  # Currently running
```

### 2. Train Model

```bash
# Train with adaptive curriculum
python code/train_liberal_education.py \
    --architecture 16x1024 \
    --curriculum data/LIBERAL_EDUCATION_CURRICULUM.json \
    --convergence-check-every 100 \
    --output-dir runs/liberal_education
```

The training loop will:
1. Start at Level 0 (Preschool)
2. Monitor convergence every 100 iterations
3. Automatically advance levels at ~60% convergence
4. Log all phase transitions
5. Train to completion at Level 5

### 3. Monitor Progress

```bash
# Watch for level advancements
tail -f runs/liberal_education/training.log | grep "Advancing"

# Check convergence metrics
tail -f runs/liberal_education/convergence_metrics.jsonl
```

---

## Expected Results

### Hypothesis Validation

**If the Liberal Education hypothesis is correct**, we should observe:

✅ **Richer L0-L3 primitives**
- Preschool-trained model has multimodal sensory primitives (visual + auditory)
- Specialist-only model has only text byte primitives
- Measurement: PCA analysis shows higher effective dimensionality in liberal model

✅ **Better cross-modal transfer**
- Liberal model maintains strong Image-Audio-Text alignment (>0.50) even in text-heavy phase
- Specialist model has weak/no cross-modal connections
- Measurement: Cosine similarity between modality activations per layer

✅ **Stronger abstract reasoning**
- Liberal model (with front-loaded ARC/physics) performs better on held-out ARC evaluation set
- Specialist model struggles with visual/spatial reasoning
- Measurement: Zero-shot ARC accuracy

✅ **More stable learning**
- Liberal model shows smoother loss curves (no sudden jumps when introducing new modalities)
- Specialist model may show instability
- Measurement: Training loss variance

### Potential Failure Modes

❌ **No benefit observed**
- Liberal and specialist models perform identically on benchmarks
- Conclusion: Time spent on early learning is wasted, jump straight to college level

❌ **Slower convergence**
- Liberal model takes 10× longer to reach same performance
- Conclusion: Efficiency matters more than richness

❌ **Pathway lock-in despite 60% rule**
- Even with early advancement, later modalities still struggle to integrate
- Conclusion: 60% threshold is wrong, need lower (40%?) or different approach

---

## Theoretical Basis

### Pathway Plasticity

Neural pathways are **most plastic during early learning**. As connections strengthen through repeated activation:

1. **Early**: Weak connections, easy to form new pathways
2. **60% convergence**: Connections stable but still malleable
3. **100% convergence**: Connections rigid, resist new formations

**Analogy**: Fresh clay (moldable) → drying clay (shapeable) → fired clay (permanent)

### Multimodal Convergence Hypothesis

**Prediction**: Cross-modal concepts (like "dog") converge at middle layers (L2-L3):

```
L0-L1:  Modality-specific primitives
        - Image: Edge detectors, color channels
        - Audio: Phoneme frequencies
        - Text: UTF-8 bytes

L2-L3:  Cross-modal convergence ← HYPOTHESIS FOCUS
        - Concept "dog" = visual dog + bark sound + text "dog"
        - All three representations align in same subspace

L4-L15: Abstract reasoning
        - Higher-order concepts built on grounded L2-L3 base
```

### Liberal Education Value

**Classical argument**: Broad foundational learning creates more versatile thinkers.

**Our test**: Does this apply to neural networks?

- **Narrow specialist**: Trained only on college-level text → weak foundations
- **Liberal education**: Trained preschool → college → rich foundations

If we're right, this validates centuries of educational philosophy *and* suggests better AI training strategies.

---

## Related Work

- **Curriculum learning** (Bengio et al.): Start easy, increase difficulty
  - Our twist: **Convergence-driven** advancement (not fixed schedules)

- **Multimodal learning**: Train on multiple modalities simultaneously
  - Our twist: **Phased introduction** (avoid pathway competition)

- **Developmental robotics**: Robots learn like children
  - Our twist: **Liberal arts curriculum** (not just sensorimotor)

- **ARC dataset** (Chollet): Visual reasoning benchmark
  - Our twist: **Front-load as training data** (teaches primitives)

---

## Citation

If you use this dataset or approach, please cite:

```bibtex
@misc{liberal_education_curriculum_2025,
  author = {r3d91ll},
  title = {Liberal Education Curriculum: A Developmental Training Dataset},
  year = {2025},
  note = {Validating broad foundational education for neural networks},
  url = {https://github.com/r3d91ll/Pallas-Athena/experiments/phase1_text_enrichment}
}
```

---

## License

- **Generated materials** (Levels 0-2): MIT License
- **Downloaded datasets**: See individual licenses (Gutenberg public domain, COCO, LibriSpeech, ESC-50)
- **Code**: MIT License

---

## Contact

Questions? Open an issue on GitHub or contact r3d91ll.

**Remember**: This isn't just an experiment in machine learning - it's a test of whether liberal education principles apply to artificial minds. If it works, we've validated centuries of pedagogical wisdom. If it doesn't, we've learned something fundamental about the difference between human and machine learning.

Either way, we win. 🎓
