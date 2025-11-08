# BDH Progressive Layer-by-Layer Training: 85 Core Primitives (Variant A)

**Experiment ID**: BDH_Progressive_85-L0
**Date**: 2025-11-08
**Status**: Design Phase
**Type**: Progressive Foundation Training with Layer 0 Constraint

---

## Objective

Implement progressive layer-by-layer training to establish **perfect compositional word formation** from ASCII primitives. This variant (A) constrains Layer 0 to learn only **85 essential English characters**, testing the hypothesis that a focused primitive set creates a cleaner compositional foundation.

---

## Hypothesis

**Primary**: Constraining Layer 0 to 85 core English primitives and training layers in isolation will create superior compositional foundations compared to traditional full-model training.

**Secondary**: The quality of this foundation can be measured by:
1. Layer specialization metrics (activation sparsity, entropy)
2. Transfer learning speed when training higher layers
3. Word reconstruction accuracy from character/syllable components

---

## Model Configuration

```python
# BDH Model Architecture
n_layers = 12
n_embd = 1200
n_head = 8
block_size = 256  # Proven size from previous experiments
vocab_size = 256  # Full vocabulary space allocated

# Layer 0 Constraint
layer0_topk = 85  # CONSTRAINED to 85 core English primitives

# Training Configuration
total_iterations = 100000
cycles = 10  # 10 cycles of 10,000 iterations each
batch_size = 1
learning_rate = 3e-4
```

**Total Parameters**: ~499.6M

---

## 85 Core English Primitives

Characters included in Layer 0 constraint:
```
Space, a-z, A-Z, 0-9, and essential punctuation: . , ! ? ' " -
Total: 85 characters
```

**Excluded**: Extended ASCII, programming symbols (# $ % & @ \ ^ ` | ~)

**Why 85?**: Previous experiments (BDH_Paper_256-L0) showed only ~82/189 neurons actively used. This focused set eliminates noise while covering all English language needs.

---

## Progressive Training Protocol

### 10-Cycle Structure (100,000 iterations total)

Each of the 10 cycles follows this exact 10,000-iteration pattern:

#### Cycle Breakdown (10,000 iterations each)

**Phase 1: Layer 0 Only** (3,000 iterations)
- **Active layers**: Layer 0 only
- **Frozen layers**: Layers 1-11
- **Training data**: Pure character sequences, frequency patterns
- **Target**: 99.9%+ character prediction accuracy
- **Purpose**: Establish perfect primitive recognition

**Phase 2: Layer 1 Only** (3,000 iterations)
- **Active layers**: Layer 1 only
- **Frozen layers**: Layers 0, 2-11
- **Training data**: Syllable formation patterns (CVC, CV, VC, etc.)
- **Target**: 98%+ syllable pattern recognition
- **Purpose**: Learn syllable composition from primitives

**Phase 3: Layer 2 Only** (2,000 iterations)
- **Active layers**: Layer 2 only
- **Frozen layers**: Layers 0-1, 3-11
- **Training data**: 1,000 most common English words with syllable boundaries
- **Target**: 95%+ word recognition
- **Purpose**: Learn word formation from syllables

**Phase 4: Compositional Integration** (2,000 iterations)
- **Active layers**: Layers 0, 1, 2 together
- **Frozen layers**: Layers 3-11
- **Training data**: Same 1,000 words, full compositional pipeline
- **Target**: 95%+ full-pipeline accuracy
- **Purpose**: Reinforce character → syllable → word composition

---

## Dataset Structure

### Core Vocabulary (Consistent Across All 100K Iterations)

**1,000 Most Common English Words** - Used throughout all cycles

Each word annotated with:
- Character sequence
- Syllable boundaries
- Phonetic patterns

Example format:
```python
{
    "word": "computer",
    "chars": ['c', 'o', 'm', 'p', 'u', 't', 'e', 'r'],
    "syllables": ["com", "pu", "ter"],
    "pattern": "CVC-CV-CVC"
}
```

### Phase-Specific Data

**Phase 1 (Layer 0)**:
- Random character sequences
- Character frequency distributions
- Individual character recognition patterns

**Phase 2 (Layer 1)**:
- Common English syllable patterns
- Syllable frequency distributions
- CVC, CV, VC, V, VCC patterns

**Phase 3 (Layer 2)**:
- 1,000 words with syllable boundaries marked
- Word completion tasks
- Partial word patterns

**Phase 4 (Integration)**:
- Full 1,000-word dataset
- Complete compositional examples
- Character → syllable → word sequences

---

## Checkpoint Strategy

Save model checkpoints every 10,000 iterations (after each complete cycle):

```
checkpoint_10k.pt   - Cycle 1 complete
checkpoint_20k.pt   - Cycle 2 complete
checkpoint_30k.pt   - Cycle 3 complete
...
checkpoint_100k.pt  - Final foundation (Cycle 10 complete)
```

Each checkpoint includes:
- Full model state
- Layer-wise activation statistics
- Training metrics history
- Cycle completion metadata

---

## Testing Strategy

### Since Layers 3-11 Remain Untrained

We cannot test full sentence generation, but we CAN evaluate foundation quality:

#### 1. Direct Foundation Tests (No Inference Required)

**Test Suite Run Every 10,000 Iterations:**

```python
foundation_tests = {
    'char_recognition': test_character_prediction(),      # Layer 0 quality
    'syllable_patterns': test_syllable_recognition(),     # Layer 1 quality
    'word_completion': test_partial_word_completion(),    # Layer 2 quality
    'word_validation': test_valid_invalid_words(),        # Compositional check
    'syllable_to_word': test_syllable_reconstruction(),   # Full pipeline
}
```

#### 2. Layer-Specific Metrics (Continuous)

Measured every 1,000 iterations:
- **Layer 0 entropy**: Should decrease to near-zero (perfect character certainty)
- **Layer 1 sparsity**: Syllable specialization patterns
- **Layer 2 clustering**: Word similarity geometry
- **Cross-layer flow**: Information transfer efficiency
- **Activation stability**: Consistency across repeated inputs

#### 3. Transfer Learning Speed Test (Critical Metric)

**Primary Foundation Quality Indicator:**

```python
def test_foundation_quality(checkpoint):
    # Clone model from checkpoint
    test_model = load_checkpoint(checkpoint)

    # Test: How fast does Layer 4 learn sentences?
    freeze_all_except(test_model, layer=4)

    iterations_to_convergence = train_until_95_percent_accuracy(
        test_model,
        simple_sentences_dataset
    )

    # Lower iterations = better foundation
    return iterations_to_convergence
```

**Excellent foundation**: Layer 4 converges in <500 iterations
**Poor foundation**: Layer 4 requires >2,000 iterations

---

## Success Criteria

### Foundation Quality Indicators

**Excellent Foundation:**
- ✓ Layer 0 character accuracy > 99.9%
- ✓ Layer 1 syllable recognition > 98%
- ✓ Layer 2 word completion > 95%
- ✓ Transfer learning: Layer 4 convergence < 500 iterations
- ✓ Low activation variance (stable representations)
- ✓ Clear layer specialization (each layer focused on its task)

**Poor Foundation:**
- ✗ High Layer 0 entropy (uncertain about characters)
- ✗ Diffuse activation patterns (no specialization)
- ✗ Slow Layer 4 learning (>2,000 iterations to converge)
- ✗ High word reconstruction errors
- ✗ Unstable outputs (different results for same input)

---

## Expected Results

### Layer Specialization Pattern

After 100,000 iterations:

```
Layer 0:  ████████████ Character primitives (99.9%+ accuracy)
Layer 1:  ████████████ Syllable patterns (98%+ recognition)
Layer 2:  ████████████ Word formation (95%+ completion)
Layer 3:  ████████████ Context (trained in integration phases)
Layers 4+: ░░░░░░░░░░░░ Untrained (ready for curriculum training)
```

### Comparison to Variant B (256-Full)

**Hypothesis**: 85-primitive constraint will show:
- Faster Layer 0 convergence (less noise)
- Cleaner primitive activation patterns
- Better English-specific foundation
- Equal or faster transfer learning speed

---

## Files

```
BDH_Progressive_85-L0/
├── README.md                       # This file
├── EXPERIMENT_NOTES.md             # Implementation log
├── code/
│   ├── train.py                    # Progressive training script
│   ├── layer_freezing.py           # Layer isolation utilities
│   ├── foundation_tests.py         # Testing framework
│   └── dataset.py                  # Multi-phase data loader
├── data/                           # Training data (symlinked)
│   ├── phase1_characters/
│   ├── phase2_syllables/
│   ├── phase3_words/
│   └── phase4_integration/
└── runs/
    └── {timestamp}/
        ├── checkpoints/            # Every 10K iterations
        ├── metrics.jsonl           # Training metrics
        ├── foundation_tests.jsonl  # Test results
        └── config.json             # Full configuration
```

---

## Next Steps After Foundation Training

Once 100K iterations complete:

1. **Run checkpoint comparison suite** across all 10 checkpoints
2. **Evaluate transfer learning speed** for each checkpoint
3. **Select optimal checkpoint** (likely 60K-100K range)
4. **Test with reasoning curricula** (GSM8K, ARC, etc.)
5. **Compare to Variant B** (256-Full) results

---

## Critical Success Factors

1. **Consistency**: Same 1,000 words used throughout all 100K iterations
2. **Isolation**: Each training phase targets ONLY its designated layers
3. **Monitoring**: Track layer-wise metrics continuously
4. **Patience**: Allow full 100K iterations - this is foundation building, not application training
5. **Testing**: Use transfer learning speed as primary foundation quality metric

---

## Design Philosophy

> "We're not training a complete model - we're building the perfect foundation for fast learning. Think piano scales before sonatas, multiplication tables before calculus."

The quality of this foundation determines how quickly higher layers learn complex reasoning tasks. A perfect foundation should enable rapid curriculum learning with minimal iterations.

---

**Last Updated**: 2025-11-08
**Status**: Awaiting dataset preparation and training script implementation
