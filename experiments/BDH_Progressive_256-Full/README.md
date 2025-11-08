# BDH Progressive Layer-by-Layer Training: Full 256 Characters (Variant B)

**Experiment ID**: BDH_Progressive_256-Full
**Date**: 2025-11-08
**Status**: Design Phase
**Type**: Progressive Foundation Training with Unconstrained Layer 0

---

## Objective

Implement progressive layer-by-layer training to establish **perfect compositional word formation** from ASCII primitives. This variant (B) allows Layer 0 to learn **all 256 ASCII characters** without constraint, testing the hypothesis that complete character coverage provides flexibility despite potential noise.

---

## Hypothesis

**Primary**: Training Layer 0 with full 256-character vocabulary (unconstrained) will create a more flexible foundation suitable for multilingual extension, though potentially with more noise during initial training.

**Secondary**: Despite unconstrained Layer 0, the progressive layer-by-layer training methodology will still achieve strong compositional foundations, potentially matching or exceeding the constrained variant in transfer learning speed.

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
layer0_topk = None  # UNCONSTRAINED - Full 256 character space

# Training Configuration
total_iterations = 100000
cycles = 10  # 10 cycles of 10,000 iterations each
batch_size = 1
learning_rate = 3e-4
```

**Total Parameters**: ~499.6M

---

## 256 Full ASCII Characters

Layer 0 learns **complete ASCII character space** (0-255):
```
All printable ASCII: Space through ~
All control characters: \n, \t, etc.
Extended ASCII: International characters, symbols
Total: 256 characters (full byte space)
```

**Advantage**: Complete coverage for multilingual/special character handling
**Challenge**: Potential noise from rarely-used characters during English training

---

## Progressive Training Protocol

### 10-Cycle Structure (100,000 iterations total)

Each of the 10 cycles follows this exact 10,000-iteration pattern:

#### Cycle Breakdown (10,000 iterations each)

**Phase 1: Layer 0 Only** (3,000 iterations)
- **Active layers**: Layer 0 only
- **Frozen layers**: Layers 1-11
- **Training data**: Pure character sequences, frequency patterns (same as Variant A)
- **Target**: 99.9%+ character prediction accuracy
- **Purpose**: Establish perfect primitive recognition
- **Note**: Layer 0 has full 256-character space to learn from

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

**IDENTICAL to Variant A**: Same 1,000 most common English words

This ensures fair comparison between constrained (85 chars) and unconstrained (256 chars) approaches.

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
- Same character sequences as Variant A
- Same frequency distributions
- Layer 0 has access to full 256-char space, but training focuses on English subset

**Phase 2 (Layer 1)**:
- Identical syllable patterns to Variant A
- Common English syllable patterns
- CVC, CV, VC, V, VCC patterns

**Phase 3 (Layer 2)**:
- Identical word dataset to Variant A
- 1,000 words with syllable boundaries marked
- Word completion tasks

**Phase 4 (Integration)**:
- Identical integration data to Variant A
- Full 1,000-word dataset
- Complete compositional examples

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
- Full model state (with unconstrained Layer 0)
- Layer-wise activation statistics
- Training metrics history
- Cycle completion metadata

---

## Testing Strategy

### Identical to Variant A

Since this is a controlled comparison, we use the **exact same testing framework** as Variant A:

#### 1. Direct Foundation Tests (Every 10,000 iterations)

```python
foundation_tests = {
    'char_recognition': test_character_prediction(),      # Layer 0 quality
    'syllable_patterns': test_syllable_recognition(),     # Layer 1 quality
    'word_completion': test_partial_word_completion(),    # Layer 2 quality
    'word_validation': test_valid_invalid_words(),        # Compositional check
    'syllable_to_word': test_syllable_reconstruction(),   # Full pipeline
}
```

#### 2. Layer-Specific Metrics (Every 1,000 iterations)

- **Layer 0 entropy**: Track noise level with unconstrained space
- **Layer 0 active neurons**: How many of 256 neurons actually activate?
- **Layer 1 sparsity**: Syllable specialization patterns
- **Layer 2 clustering**: Word similarity geometry
- **Cross-layer flow**: Information transfer efficiency
- **Activation stability**: Consistency across repeated inputs

#### 3. Transfer Learning Speed Test (Critical Metric)

**Primary comparison point with Variant A:**

```python
def test_foundation_quality(checkpoint):
    test_model = load_checkpoint(checkpoint)
    freeze_all_except(test_model, layer=4)

    iterations_to_convergence = train_until_95_percent_accuracy(
        test_model,
        simple_sentences_dataset
    )

    return iterations_to_convergence
```

**Key Question**: Does unconstrained Layer 0 achieve similar transfer learning speed to constrained (85 chars)?

---

## Success Criteria

### Foundation Quality Indicators

**Excellent Foundation:**
- ✓ Layer 0 character accuracy > 99.9% (on English subset)
- ✓ Layer 1 syllable recognition > 98%
- ✓ Layer 2 word completion > 95%
- ✓ Transfer learning: Layer 4 convergence < 500 iterations
- ✓ Low activation variance (stable representations)
- ✓ Layer 0 focuses on relevant characters (not diffuse across all 256)

**Poor Foundation:**
- ✗ Diffuse Layer 0 activations (all 256 neurons equally active)
- ✗ Slow Layer 4 learning (>2,000 iterations to converge)
- ✗ High word reconstruction errors
- ✗ Unstable outputs
- ✗ Noise from rarely-used characters

---

## Expected Results

### Layer Specialization Pattern

After 100,000 iterations:

```
Layer 0:  ████████████ Character primitives (99.9%+ accuracy, focus on English subset)
Layer 1:  ████████████ Syllable patterns (98%+ recognition)
Layer 2:  ████████████ Word formation (95%+ completion)
Layer 3:  ████████████ Context (trained in integration phases)
Layers 4+: ░░░░░░░░░░░░ Untrained (ready for curriculum training)
```

### Comparison to Variant A (85-Constrained)

**Hypothesis**: 256-full unconstrained will show:
- **Slower initial Layer 0 convergence** (more noise, larger search space)
- **Potentially diffuse primitive activations** (using >85 neurons)
- **Similar final performance** if progressive methodology is sound
- **Better flexibility** for future multilingual extension

**Alternative Hypothesis**: Progressive training is powerful enough that constraint doesn't matter - both variants achieve similar quality.

### Key Metrics for Comparison

| Metric | Variant A (85) | Variant B (256) | Winner? |
|--------|----------------|-----------------|---------|
| Layer 0 convergence speed | TBD | TBD | TBD |
| Layer 0 active neurons | ~80-85 | TBD | TBD |
| Transfer learning speed | TBD | TBD | **Critical** |
| Word completion accuracy | TBD | TBD | TBD |
| Foundation stability | TBD | TBD | TBD |

---

## Files

```
BDH_Progressive_256-Full/
├── README.md                       # This file
├── EXPERIMENT_NOTES.md             # Implementation log
├── code/
│   ├── train.py                    # Progressive training script
│   ├── layer_freezing.py           # Layer isolation utilities
│   ├── foundation_tests.py         # Testing framework
│   └── dataset.py                  # Multi-phase data loader
├── data/                           # Training data (SHARED with Variant A)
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

**Note**: Data is **shared** with Variant A to ensure fair comparison. Only difference is Layer 0 constraint configuration.

---

## Next Steps After Foundation Training

Once 100K iterations complete:

1. **Run checkpoint comparison suite** across all 10 checkpoints
2. **Evaluate transfer learning speed** for each checkpoint
3. **Compare directly to Variant A** (85-constrained) results
4. **Analyze Layer 0 activation patterns** - how many neurons actually used?
5. **Determine optimal approach** for production training

---

## Critical Success Factors

1. **Identical data to Variant A**: Ensures fair comparison
2. **Same testing framework**: Direct apples-to-apples comparison
3. **Isolation**: Each training phase targets ONLY its designated layers
4. **Monitoring**: Track Layer 0 neuron utilization carefully
5. **Patience**: Full 100K iterations to see if unconstrained catches up

---

## Design Philosophy

> "The question isn't whether 256 characters CAN work - it's whether constraint is NECESSARY for optimal foundations. Progressive training may be powerful enough to work either way."

This experiment tests the necessity of Layer 0 constraint. If Variant B achieves similar transfer learning speed, it suggests the progressive methodology is robust regardless of constraint. If Variant A wins significantly, it validates the importance of focused primitive sets.

---

## Research Value

**If Variant B wins or ties**: Progressive layer training is powerful enough to overcome constraint limitations - simplifies future architecture decisions.

**If Variant A wins significantly**: Validates importance of architectural constraints for primitive formation - informs future BDH designs.

**Either outcome is valuable** for understanding compositional learning foundations.

---

**Last Updated**: 2025-11-08
**Status**: Awaiting dataset preparation and training script implementation
