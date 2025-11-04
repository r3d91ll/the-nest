# Phase 2: Grokking Study - Liberal Education Curriculum

## Research Question

**Does continued curriculum cycling with progressive sampling after initial convergence induce grokking - a phase transition from memorization to true cross-modal reasoning?**

## Experiment Overview

This experiment tests whether "overtraining" through repeated curriculum cycles can induce the delayed generalization phenomenon known as grokking, specifically in the context of multimodal reasoning.

### Key Hypothesis

By training to full convergence (95%+) on a **unified 6-level dataset** with progressive curriculum sampling weights, then cycling through the curriculum repeatedly, the model will eventually experience a phase transition where:
- Generalization gap collapses (val_loss - train_loss < 0.05)
- Cross-modal reasoning emerges as unified abstract reasoning
- The model "groks" that reasoning patterns are universal across modalities

### Critical Design Principle: Unified Dataset Approach

**Levels are SAMPLING DISTRIBUTIONS, not training phases.**

- ❌ WRONG: Train Level 0 to convergence → switch to Level 1 → switch to Level 2
- ✅ CORRECT: Load entire 6-level dataset → sample uniformly from all levels → measure convergence on ENTIRE vector space

The curriculum weights are **uniform** throughout training: `[0.17, 0.17, 0.17, 0.17, 0.16, 0.16]`. This ensures a consistent data distribution, which is essential for grokking to emerge. Convergence is measured on the FULL unified dataset, not per-level metrics.

## Experimental Design

### Continuous Training with Uniform Curriculum Sampling
- Train on unified 6-level dataset for **7-10 days continuously**
- **Uniform curriculum weights** throughout entire training:
  - **All training** (Days 1-10): `[0.17, 0.17, 0.17, 0.17, 0.16, 0.16]` (equal sampling from all levels)
  - **No weight shifting** - consistent data distribution is key for grokking
  - Model learns patterns from ALL levels simultaneously
- **Automatic early stopping** when grokking detected (≥3/5 criteria met)
- **Key metric**: Evaluate on ALL 6 levels simultaneously, not level-specific convergence

### Grokking Through Extended Training

Grokking requires **consistent exposure to the same data distribution**:
- Same unified dataset presented repeatedly
- **Uniform sampling** from all 6 levels throughout training
- No moving target - model sees the same distribution continuously
- Grokking expected to emerge when model transitions from memorization to generalization
- Simple approach: Just train for 7-10 days with uniform weights

### Grokking Detection Criteria

Model will automatically stop when ≥3 of these 5 criteria are met:

1. **Generalization Gap Collapse**: val_loss - train_loss < 0.05 (from >0.5)
2. **Plateau → Sudden Drop**: Val loss plateaus, then drops >30% rapidly
3. **Sustained Improvement**: Continuing downward trend (not noise)
4. **Cross-Modal Transfer**: L3 metrics improve on validation set
5. **Statistical Stability**: Metrics stable over evaluation window

## Pedagogical Innovation: Rapid Progression Curriculum

### Design Principle: Foundational Primitives Enable Acceleration

By establishing **strong foundational primitives** in Levels 0-1 (arithmetic, OS operations, visual reasoning), we enable **rapid acceleration** through higher-level concepts in Levels 2-5.

### Unified 6-Level Curriculum

#### Level 0: Foundational Logic (Preschool)
**Arithmetic Fundamentals:**
- Single-digit addition, subtraction
- Counting, number recognition
- Basic arithmetic as foundational logic

**Visual Reasoning (ARC Puzzles):**
- **Dataset**: 100% of ARC benchmark (1/6 distributed here = ~200 puzzles)
- **Purpose**: Pattern transformations, logical rules, visual abstractions
- **Format**: 28×28 grids, 0-9 encoding
- **Distribution**: Equal reinforcement across all 6 levels (not 20/80 split)

**Auditory Grounding (Speech Patterns):**
- **Dataset**: LibriSpeech + ESC-50
- **Purpose**: Temporal patterns, phoneme relationships, sound→meaning
- **Format**: 28×28 mel-spectrograms, 0-9 encoding

**Multimodal Grounding:**
- **Dataset**: COCO 2017 images + captions
- **Purpose**: Connect abstract concepts to real-world grounding

#### Level 1: Building Complexity (Kindergarten)
**Arithmetic Progression:**
- Multi-digit operations
- Multiplication tables
- Division basics

**OS Operations (Start):**
- **Datasets**:
  - Linux/macOS Commands (Kaggle: vaibhavdlights/linuxcmdmacos-commands)
  - Unix Commands (HuggingFace: harpomaxx/unix-commands)
- **Purpose**: Cause-effect relationships, sequential logic, tool use
- **Format**: Command syntax, descriptions, examples, outputs

**Visual Reasoning:** 1/6 of ARC puzzles (~200)

#### Level 2: Abstraction with Code (Elementary)
**Mathematical Abstraction:**
- Pre-algebra concepts demonstrated through Python
- Teaching coding alongside math
- Variables, expressions, simple functions

**OS Operations (Continue):** Advanced command patterns

**Visual Reasoning:** 1/6 of ARC puzzles (~200)

#### Level 3: Symbolic Manipulation (Middle School)
**Algebra with Python:**
- Algebraic expressions and equations
- Functions and transformations
- Code as mathematical notation

**OS Operations (Complete):** Scripting and automation

**Visual Reasoning:** 1/6 of ARC puzzles (~200)

#### Level 4: Advanced Math (High School)
**Pre-Calculus with Python:**
- Trigonometry, exponentials, logarithms
- Sequences and series
- Mathematical modeling

**Visual Reasoning:** 1/6 of ARC puzzles (~200)

#### Level 5: Higher-Order Math (College)
**Calculus & Statistics with Python:**
- Derivatives, integrals
- Statistical analysis
- Probability theory
- Scientific computing

**Visual Reasoning:** 1/6 of ARC puzzles (~200)

### The Cross-Modal Reasoning Insight

**Key Innovation**: Primitives are established EARLY, enabling rapid progression.

The model learns that:
- A **pattern** in visual space (ARC)
- A **sequence** in command space (bash)
- An **arithmetic operation** in mathematical space
- A **transformation** in auditory space (speech)

...are all manifestations of the **SAME underlying reasoning primitives**.

### Expected Grokking Moment

After repeated cycling at 95% convergence, the model should experience:

**"Oh! Reasoning patterns are universal! The logic I use for arithmetic is the SAME logic for ARC visual transformations, OS command sequences, and algebraic manipulation!"**

This is the phase transition from:
- **Memorization**: Modality-specific and level-specific tricks
- **Generalization**: Unified abstract reasoning applicable across all modalities and complexity levels

## Comparison to Phase 1

| Aspect | Phase 1 (Baseline) | Phase 2 (Grokking Study) |
|--------|-------------------|------------------------|
| Training Approach | Sequential level advancement (WRONG) | Unified dataset with curriculum weights (CORRECT) |
| Convergence | 50-80% per level | Continuous training for 7-10 days |
| Training Strategy | Stops after curriculum | Continuous cycling through curriculum weights |
| Duration | ~7-10 days | 7-10 days (with early stopping if grokking detected) |
| Goal | Learn curriculum | Induce grokking through extended training |
| Dataset | Original multimodal | + ARC (100%) + OS commands + rapid progression math |
| ARC Distribution | None | 1/6 per level (~200 puzzles × 6 levels = 1,200 total) |
| Arithmetic | Starts at Level 2 | Starts at Level 0 (foundational) |
| Math Progression | Limited | Arithmetic → Calculus (rapid progression) |
| Grokking Detection | N/A | Real-time monitoring of 5 criteria |

## Hardware Configuration

- **GPU**: cuda:1 (GPU1) - Phase 1 runs on GPU0
- **Dashboard**: Port 8051 (8050 used by phase1)
- **Model**: 403M parameters (same as phase1)
- **Batch Size**: 1 (same as phase1)
- **Learning Rate**: 0.001 (same as phase1)

## Data Configuration

### Train/Validation Split
- **80/20 split** to measure generalization gap
- Validation set held constant for grokking detection
- Train and val sets used at all curriculum levels

### Unified Dataset Composition

**Total Dataset**: All 6 levels loaded simultaneously at training start

**Dataset Components**:
- **Arithmetic**: Level 0 (single-digit) → Level 5 (calculus/statistics)
- **Visual Reasoning**: 100% of ARC benchmark (~1,200 puzzles), distributed equally (1/6 per level = ~200 each)
- **OS Operations**: Levels 1-3 (Linux/macOS + Unix command datasets)
- **Auditory**: LibriSpeech + ESC-50 (all levels)
- **Multimodal Grounding**: COCO 2017 (all levels)
- **Text**: Progressive complexity across levels
- **Python Code**: Levels 2-5 (teaching coding alongside math)

**Curriculum Weights** (determine sampling probability):
- **Uniform throughout training**: `[0.17, 0.17, 0.17, 0.17, 0.16, 0.16]`
- Equal sampling from all levels simultaneously
- No bias toward early or late levels
- Consistent distribution is essential for grokking

**Key Difference from Phase 1**: No discrete "level advancement" - continuous uniform sampling from unified dataset

## Implementation Details

### UnifiedCurriculumDataLoader

The training script will use a `UnifiedCurriculumDataLoader` class that:

1. **Loads all 6 levels at initialization** (not on-demand)
2. **Maintains uniform curriculum weights** as a 6-element probability distribution
3. **Samples batches** by randomly selecting level according to weights
4. **Weights remain constant** throughout training (no progression)
5. **Evaluates convergence** on entire unified dataset, not per-level

**Uniform curriculum weights** (constant throughout training):
```python
UNIFORM_WEIGHTS = [0.17, 0.17, 0.17, 0.17, 0.16, 0.16]

# Weights NEVER change - consistent distribution is key for grokking
def get_curriculum_weights():
    return UNIFORM_WEIGHTS
```

**Why uniform weights?**
- Grokking requires **consistent data distribution**
- Shifting weights = moving target for the model
- Uniform sampling allows model to find patterns across ALL levels simultaneously
- No artificial bias toward early or late levels

**Key difference from sequential approach**:
- ❌ OLD: `if convergence > 0.95: advance_to_next_level()`
- ✅ NEW: `weights = UNIFORM_WEIGHTS  # Never changes!`

### Convergence Measurement

**Full Dataset Evaluation**:
```python
def evaluate_convergence(model, dataloader):
    """Evaluate on ENTIRE unified dataset."""
    total_loss = 0.0
    total_samples = 0

    # Iterate through ALL 6 levels
    for level in range(6):
        for batch in dataloader.get_level_batches(level):
            loss = model.evaluate(batch)
            total_loss += loss * len(batch)
            total_samples += len(batch)

    return total_loss / total_samples
```

## Success Metrics

### Primary Success (Grokking Detected)
- ✓ Automatic detection triggers before MAX_CYCLES
- ✓ Clear inflection point in validation metrics
- ✓ Generalization gap collapses
- ✓ Cross-modal transfer improves
- ✓ Sustained improvement (not noise)

### Secondary Success (No Grokking)
- Also informative! Suggests:
  - Architecture limitations at 403M parameters
  - Need for different curriculum structure
  - Alternative approaches (data augmentation, regularization)

### Metrics Tracking

**Every 100 iterations**:
- train_loss, val_loss
- generalization_gap (val - train)
- val_accuracy
- current_curriculum_weights
- grokking_criteria (5 boolean values)
- grokking_score (0-5)

**Every 500 iterations**:
- Full grokking diagnostic output
- Cross-modal L3 metrics (image, audio, text validation accuracy)
- Checkpoint saved

**Real-time Dashboard Monitoring**:
- 5 grokking criteria visualizations
- Generalization gap plot with threshold
- Plateau/drop detection markers
- Cross-modal transfer metrics
- Statistical stability indicator
- **Alert when grokking_score ≥ 3**

## Expected Outcomes

### Scenario 1: Early Grokking (Days 2-4)
- **Interpretation**: Curriculum cycling induces rapid grokking
- **Next Steps**: Analyze what triggered the transition
- **Publication**: Strong evidence for curriculum-induced grokking in multimodal learning

### Scenario 2: Mid-Point Grokking (Days 5-7)
- **Interpretation**: Grokking requires moderate extended training
- **Next Steps**: Characterize the convergence timeline and curriculum weight influence
- **Publication**: Evidence for delayed generalization through curriculum cycling

### Scenario 3: Late Grokking (Days 8-10)
- **Interpretation**: Grokking requires extensive overtraining
- **Next Steps**: Determine if additional training days would help
- **Publication**: Study of extended training requirements for grokking

### Scenario 4: No Grokking (After 10 days)
- **Interpretation**: Insufficient scale, wrong architecture, or curriculum issues
- **Next Steps**:
  - Try larger model (1B+ parameters)
  - Adjust curriculum weight progression schedule
  - Consider alternative regularization or training strategies
- **Publication**: Negative result still valuable - documents limitations and informs future work

## File Structure

```
phase2_grokking_study/
├── README.md                          # This file
├── code/
│   ├── train_grokking.py             # Main training script
│   ├── grokking_detector.py          # Detection logic
│   └── process_os_commands.py        # Process OS command datasets
├── data/
│   ├── arc_puzzles/                  # ARC benchmark data
│   ├── os_commands/                  # Processed command datasets
│   └── processed/                    # Multimodal data from phase1
├── runs/
│   └── grokking_YYYYMMDD_HHMMSS/    # Experiment runs
│       ├── config.json               # Experiment configuration
│       ├── metrics.jsonl             # Training metrics
│       ├── checkpoints/              # Model checkpoints
│       └── README.md                 # Auto-generated run documentation
├── launch_with_dashboard.sh          # Launch script
└── training.log                       # Training output

```

## References

- **Phase 1 Baseline**: `../phase1_text_enrichment/`
- **ARC Benchmark**: Chollet, F. (2019). The Measure of Intelligence
- **Grokking Paper**: Power et al. (2022). Grokking: Generalization Beyond Overfitting
- **Liberal Education Hypothesis**: Original curriculum design from phase1

## Status

- [x] Experiment design complete
- [ ] Data processing (ARC + OS commands)
- [ ] Training script implementation
- [ ] Grokking detection implementation
- [ ] Dashboard integration
- [ ] Launch and monitoring
- [ ] Analysis and publication

---

**Created**: 2025-11-02
**Updated**: 2025-11-02 (Simplified to 7-10 day continuous training)
**Status**: Design Phase - Documentation Complete
**GPU**: cuda:1 (Reserved)
**Expected Duration**: 7-10 days (with early stopping if grokking detected)
