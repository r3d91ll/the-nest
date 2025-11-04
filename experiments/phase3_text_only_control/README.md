# Phase 3: Text-Only Control Experiment

**Status**: 🟡 Design Phase - Awaiting Approval
**Created**: 2025-11-03
**GPU Assignment**: TBD (cuda:0 or cuda:1)
**Dashboard Port**: 8053 (or next available)

## Research Question

**Does the dense activation pattern observed in Phase 1 and Phase 2 result from:**
1. **Multimodal training complexity** (mixing text, audio, image), OR
2. **Inherent BDH architecture behavior** (occurs even with single modality)?

## Hypothesis

**Primary Hypothesis**: Dense activation is caused by multimodal training complexity. A text-only model should show sparser representations.

**Alternative Hypothesis**: Dense activation is inherent to BDH. Even text-only training will use 66-100% of neurons.

**Null Hypothesis**: No difference in activation density between multimodal and unimodal training.

## Experimental Design

### Control Variables (Same as Phase 1 & 2)

- **Architecture**: 403M parameter BDH
  - n_embd: 1024
  - n_layer: 16
  - n_head: 16
  - vocab_size: 256
  - Sparse dimension: 8,192 per head (131,072 total)
- **Optimizer**: AdamW
- **Learning rate**: 0.001
- **Batch size**: 1
- **Block size**: 256

### Independent Variables (CHANGED)

**1. Dataset Composition**: Text-only (no audio, no images)

**2. Training Regime**: Curriculum Cycling (NEW!)
- **Phase 1/2**: Uniform random sampling (any level, any time)
- **Phase 3**: Sequential curriculum cycling (L0→L1→L2→...→L5, repeat)

**Curriculum Cycling Approach**:
```
Cycle 1:
  Batch 1:  L0 - Preschool (characters: a, b, c, +, -)
  Batch 2:  L1 - Kindergarten (syllables: ba, ca, mis, pre, ing)  ← CRITICAL!
  Batch 3:  L2 - Grade School (words: cat, dog, miss, align, 3+4=7)
            ↑ Basic composition COMPLETE
  Batch 4:  L3 - Middle School (sentences, multi-step: "The cat runs fast because...")
  Batch 5:  L4 - High School (paragraphs, functions, control flow)
  Batch 6:  L5 - College (algorithms, recursion, abstract reasoning)

Cycle 2: (repeat the progression)
  Batch 7:   L0 again (characters)
  Batch 8:   L1 again (syllables)
  Batch 9:   L2 again (words)
  Batch 10:  L3 again (sentences + reasoning)
  ...
```

**Key Point**:
- **L0-L2**: Completes basic linguistic composition (characters → syllables → words)
- **L3-L5**: Increasingly difficult COGNITIVE tasks (not linguistic levels!)
- Every cycle reinforces primitives first, then builds complexity

**Why Level 1 (Syllables) is Critical**:
- Bridges the gap between characters and words
- Teaches compositional reuse: "mis" + "align" = "misalign"
- Same syllable can be word ("miss") or prefix ("mis-")
- Without this, model might not learn that complex words are built from reusable parts!

**Why L3+ is Different**:
- L0-L2: Learning linguistic STRUCTURE (how symbols compose)
- L3-L5: Learning cognitive COMPLEXITY (reasoning, abstraction, algorithms)
- By L3, model has all the linguistic building blocks - now it's about using them for harder tasks!

**Include**:
- ✅ Arithmetic text (Level 1-2)
- ✅ Python code (Level 3-4)
- ✅ IPA text representations (Level 5-6)
  - Keep: `/æ/ /k/ /æ/ /t/` (IPA symbols as text)
  - Remove: Corresponding audio spectrograms

**Exclude**:
- ❌ Audio spectrograms (ESC-50, LibriSpeech, phonetics)
- ❌ Image pixel patches (COCO captions)

### Two-Phase Training

#### Phase 3a: Text Convergence (90%)

**Objective**: Train to 90% convergence (NOT full overfitting like Phase 1)

**Stopping Criterion**: Train loss drops to 10% of initial value
- Example: If initial loss = 3.5, stop at train_loss = 0.35

**Why 90%?**:
- Phase 1 trained to near-zero loss (0.000010) → severe overfitting
- Phase 3a stops earlier to test if partial convergence already shows dense activation
- Matches Phase 2's starting point (after 90% convergence in pre-training)

**Save**: `BDH-text-converged90.pt`

#### Phase 3b: Text Grokking

**Objective**: Continue training until full grokking (≥3/5 criteria)

**Starting Point**: Load `BDH-text-converged90.pt`

**Stopping Criterion**: Same 5-criteria grokking detector as Phase 2
1. Gap collapse (gap < 0.05)
2. Plateau drop (30% reduction from baseline)
3. Sustained improvement (5 consecutive iterations)
4. Cross-modal transfer (N/A for single modality - auto-pass)
5. Statistical stability (variance < 0.02)

**Note**: Cross-modal transfer criterion auto-passes since there's only one modality

**Save**: `BDH-text-grokked.pt`

## Curriculum Levels (Education Analogy)

### Level 0: Preschool - Characters (~5,000 samples)
**Individual characters, digits, operators**

Examples:
```
a b c d e f g ... z
A B C D E F G ... Z
0 1 2 3 4 5 6 7 8 9
+ - * / = ( ) [ ] { }
```

**Purpose**: Establish atomic tokens, the building blocks
**Cognitive Task**: Learn to recognize individual symbols

### Level 1: Kindergarten - Syllables & Morphemes (~7,000 samples)
**Syllables, prefixes, suffixes, simple bigrams**

Examples:
```
ba ca da ra ta        (syllables)
mis pre un re dis     (prefixes)
ing ed er est ly      (suffixes)
th ch sh wh ph        (digraphs)
2 3 7 12              (small numbers)
```

**Purpose**: CRITICAL compositional layer - how characters combine into reusable units
**Cognitive Task**: Learn compositional reuse

**Why this matters**:
- "miss" (word) vs "mis-" (prefix) share the same syllable
- "align" vs "mis-align" reuse syllables compositionally
- Without this level, model might not learn compositional reuse!

### Level 2: Grade School - Words & Simple Operations (~8,000 samples)
**Complete words, single arithmetic operations**

Examples:
```
cat dog run walk eat miss align understand
3 + 4 = 7
8 - 2 = 6
5 * 3 = 15
The cat runs.
```

**Purpose**: Show how syllables compose into words, complete basic linguistic composition
**Cognitive Task**: Simple word recognition, single-step arithmetic

**IMPORTANT**: Basic composition (characters → syllables → words) is COMPLETE by end of L2!

---

**From L3 onwards: Increasingly difficult cognitive tasks, not linguistic levels**

### Level 3: Middle School - Sentences & Multi-step Reasoning (~8,000 samples)
**Multi-word sentences, multi-step operations, simple logic**

Examples:
```
The cat runs fast because it is scared.
I miss my dog who lives far away.
The data is misaligned due to sensor error.
(3 + 4) * 2 = 14
12 / (2 + 2) = 3
if x > 5: return True
```

**Purpose**: Multi-step reasoning, cause-and-effect, simple conditionals
**Cognitive Task**: Chain multiple concepts, understand relationships

### Level 4: High School - Paragraphs & Functions (~8,000 samples)
**Multi-sentence coherence, named abstractions, control flow**

Examples:
```python
def factorial(n):
    result = 1
    for i in range(1, n+1):
        result *= i
    return result

def is_prime(n):
    if n < 2: return False
    for i in range(2, int(n**0.5)+1):
        if n % i == 0: return False
    return True
```

**Multi-paragraph text**:
```
The experiment failed due to multiple factors.
First, the temperature was too high...
Second, the calibration was incorrect...
Therefore, we must restart with new parameters.
```

**Purpose**: Extended reasoning, procedural abstraction, structured arguments
**Cognitive Task**: Maintain coherence across multiple steps, understand procedures

### Level 5: College Undergrad - Algorithms & Abstract Reasoning (~9,000 samples)
**Recursive algorithms, complex data structures, abstract concepts**

Examples:
```python
def quicksort(arr):
    if len(arr) <= 1: return arr
    pivot = arr[len(arr)//2]
    left = [x for x in arr if x < pivot]
    middle = [x for x in arr if x == pivot]
    right = [x for x in arr if x > pivot]
    return quicksort(left) + middle + quicksort(right)

class TreeNode:
    def __init__(self, val):
        self.val = val
        self.left = None
        self.right = None
```

**Purpose**: Complex algorithmic thinking, recursion, abstract data structures
**Cognitive Task**: Maximum complexity reasoning, recursive composition

## Dataset Composition

**Total Dataset Size**: ~45,000 samples (vs. 239,205 in Phase 1/2)

**Curriculum Distribution**:
- Level 0 (characters): 3,000 samples (7%)
- Level 1 (syllables): 7,000 samples (15%) ← CRITICAL!
- Level 2 (words): 7,000 samples (15%)
- Level 3 (sentences): 7,000 samples (15%)
- Level 4 (paragraphs): 7,000 samples (15%)
- Level 5 (functions): 7,000 samples (15%)
- Level 6 (algorithms): 7,000 samples (15%)

**Total**: 45,000 samples across 7 compositional levels

**Data Split**:
- Train: 80% (~36,000 samples)
- Validation: 20% (~9,000 samples)

## Why Curriculum Cycling Should Induce Sparsity

### Theoretical Motivation

**Problem with Random Sampling** (Phase 1/2):
```
Iteration 1: See complex algorithm
Iteration 2: See letter "a"
Iteration 3: See medium function
→ No pressure to build compositionally
→ Model uses all neurons to memorize random patterns
```

**Solution: Curriculum Cycling** (Phase 3):
```
Every cycle:
  Step 1: See primitives (a, b, c, +, -)
  Step 2: See how they compose (cat, 3+4)
  Step 3: See higher compositions (sentences, expressions)
  Step 4: See complex patterns (algorithms)

→ Constant pressure to reuse primitives
→ Early layers learn atoms, later layers learn compositions
→ Natural hierarchy emerges
```

### Compositional Hierarchy (Visual)

```
Level 6: Algorithms
         ↑ (compose)
Level 5: Functions
         ↑ (compose)
Level 4: Paragraphs
         ↑ (compose)
Level 3: Sentences → "The data is misaligned."
         ↑ (compose)
Level 2: Words → "misaligned" = "mis" + "align"
         ↑ (compose)
Level 1: SYLLABLES → "mis", "al", "ign" ← CRITICAL BRIDGE!
         ↑ (compose)
Level 0: Characters → m, i, s, a, l, i, g, n
```

**Without Level 1**: Characters → Words (HUGE GAP, no composition learning)
**With Level 1**: Characters → Syllables → Words (SMOOTH PROGRESSION)

### Expected Neuron Activation Pattern

**Model Layer 0** (Post-tokenizer):
- Should learn ~100-500 character detectors
- "a", "b", "m", "i", "s", "+" detectors
- **Prediction**: 1-5% active (very sparse!)

**Model Layer 1-2** (Syllable composition):
- Should learn ~500-2000 syllable detectors
- "mis", "pre", "ing", "ba", "ca" neurons
- Reuse character detectors from Layer 0
- **Prediction**: 5-15% active

**Model Layer 3-4** (Word composition):
- Should learn ~2000-5000 word neurons
- "misaligned" = compose("mis", "align")
- "cat" = compose("c", "a", "t")
- **Prediction**: 10-20% active

**Model Layer 5-8** (Sentence/higher composition):
- Complex pattern compositions
- Reuse word/syllable primitives
- **Prediction**: 15-30% active

**Contrast with Phase 1/2**:
- Phase 1/2: 66-100% active (dense, no hierarchy)
- Phase 3: 1-30% active (sparse, hierarchical, compositional)

## Expected Outcomes

### Scenario A: Curriculum Cycling Induces Sparsity (PRIMARY HYPOTHESIS)

**Prediction**:
- Phase 3a (90% convergence): 10-30% neuron activation (sparse)
- Phase 3b (grokked): 5-15% neuron activation (very sparse)
- ~100-1000 active neurons per layer (closer to hypothesis)

**Interpretation**: Dense activation in Phase 1/2 was due to juggling three modalities

### Scenario B: BDH Architecture Causes Dense Activation

**Prediction**:
- Phase 3a (90% convergence): 60-90% neuron activation (dense)
- Phase 3b (grokked): 60-90% neuron activation (dense)
- ~80k-120k active neurons per layer (same as Phase 1/2)

**Interpretation**: BDH naturally uses full representational capacity regardless of modality

### Scenario C: Partial Effect

**Prediction**:
- Phase 3a: 40-60% neuron activation (moderately dense)
- Phase 3b: 30-50% neuron activation (moderately dense)
- Improvement but not dramatic

**Interpretation**: Both multimodal complexity AND architecture contribute to density

## Success Metrics

### Primary Metrics

1. **Active Neuron Count** (threshold: >0.01)
   - Layer 0, 1, 2 analysis
   - Compare to Phase 1 (107k-131k) and Phase 2 (116k-131k)

2. **Sparsity Percentage**
   - Target: >95% sparse (hypothesis prediction)
   - Phase 1/2 baseline: 0-34% sparse (very dense)

3. **Grokking Achievement**
   - Phase 3a: Should NOT grok (stops at 90%)
   - Phase 3b: Should grok (≥3/5 criteria)

### Secondary Metrics

4. **Train/Val Gap Evolution**
   - Phase 3a: Gap should remain moderate (~0.2-0.5)
   - Phase 3b: Gap should collapse (<0.05)

5. **Cross-Phase Comparison**
   - Does text-only show different density trends?
   - Is the 90% → grokked transition smoother?

6. **Convergence Speed**
   - Fewer samples → faster iterations
   - Expected: 2-3x faster than Phase 1/2

## Hardware Configuration

**GPU Assignment**: TBD (cuda:0 or cuda:1)
- Phase 2 currently on cuda:1 (iteration 11,450+)
- Phase 3 can run on cuda:0 (currently idle)

**Estimated Runtime**:
- Phase 3a: ~4-6 hours (45k samples vs 239k)
- Phase 3b: ~8-12 hours (depends on grokking speed)
- Total: ~12-18 hours for both phases

**Disk Usage**:
- Checkpoints: ~4.6 GB each
- Expected: ~20-30 checkpoints → ~100-150 GB

## Dashboard Integration

**Port**: 8053 (Phase 1 on 8052, Phase 2 on 8050)

**Metrics to Display**:
1. Train/Val loss curves
2. Grokking score (0/5 → 3/5)
3. Active neuron counts (real-time tracking)
4. GPU/CPU utilization
5. Dataset composition (text-only indicator)

## Comparison Matrix

| Experiment | Modalities | Samples | Sampling Strategy | Convergence | Dense Activation? | Grokking? |
|------------|-----------|---------|-------------------|-------------|-------------------|-----------|
| **Phase 1** | Text, Audio, Image | 239k | **Random** (uniform) | Full (overfit) | ✅ Yes (82-100%) | ❌ No |
| **Phase 2** | Text, Audio, Image | 239k | **Random** (uniform) | 90% → grokking | ✅ Yes (89-100% at 2/5) | 🟡 Partial (2/5) |
| **Phase 3a** | Text only | 45k | **Curriculum cycling** (L0→L5) | 90% | ❓ Predicted: Sparse (10-30%) | ❌ No (by design) |
| **Phase 3b** | Text only | 45k | **Curriculum cycling** (L0→L5) | Grokked | ❓ Predicted: Very sparse (5-15%) | ✅ Yes (≥3/5) |

### Key Differences

**Phase 1/2** (Baseline):
- Random uniform sampling from all levels
- Model sees L5 algorithm, then L0 letter, then L3 function (no order)
- No inductive bias towards compositional structure
- Result: Dense activation (66-100%)

**Phase 3** (Experimental):
- Sequential curriculum cycling: L0→L1→L2→L3→L4→L5, repeat
- Model always sees primitives BEFORE compositions
- Strong inductive bias towards hierarchical composition
- Prediction: Sparse activation (5-30%)

## Analysis Plan

### Checkpoint Analysis Points

1. **Phase 3a - 90% Convergence**:
   - Save: `BDH-text-converged90.pt`
   - Analyze: Active neuron counts (Layer 0, 1, 2)
   - Compare: Phase 1 (full overfit) vs Phase 3a (90% converged)

2. **Phase 3b - Grokked Model**:
   - Save: `BDH-text-grokked.pt`
   - Analyze: Active neuron counts after grokking
   - Compare: Phase 2 (2/5 multimodal) vs Phase 3b (≥3/5 text-only)

### Cross-Modal Primitive Analysis

**Script**: `analyze_crossmodal_primitives.py` (already developed)

**Modifications Needed**:
- Handle single-modality case (no cross-modal overlap to compute)
- Analyze text-only activation patterns
- Compare within-text diversity (arithmetic vs. Python vs. IPA)

### Statistical Tests

1. **Independent t-test**: Phase 1 vs Phase 3a neuron counts
2. **Paired t-test**: Phase 3a vs Phase 3b (same model, pre/post grokking)
3. **ANOVA**: Phase 1 vs Phase 2 vs Phase 3a vs Phase 3b

## Implementation Checklist

### Data Preparation

- [ ] Create text-only dataset loader
- [ ] Verify arithmetic samples (~25k)
- [ ] Verify Python code samples (~20k)
- [ ] Verify IPA text (no audio) is included
- [ ] Split train/val (80/20)
- [ ] Document dataset statistics

### Training Scripts

- [ ] `train_text_convergence.py` (Phase 3a - stop at 90%)
- [ ] `train_text_grokking.py` (Phase 3b - continue to grok)
- [ ] Convergence detection (10% of initial loss)
- [ ] Grokking detector (reuse from Phase 2)
- [ ] Checkpoint saving logic

### Dashboard

- [ ] Adapt `live_monitor.py` for text-only experiment
- [ ] Display "Text-Only Control" indicator
- [ ] Track convergence percentage
- [ ] Track grokking score

### Analysis Scripts

- [ ] Modify `analyze_crossmodal_primitives.py` for single modality
- [ ] Create comparison script (Phase 1/2/3 side-by-side)
- [ ] Statistical significance tests

### Launch Scripts

- [ ] `launch_phase3a.sh` (convergence)
- [ ] `launch_phase3b.sh` (grokking)
- [ ] Integrated dashboard launch

## Files and Directories

```
phase3_text_only_control/
├── README.md                          # This file
├── code/
│   ├── train_text_convergence.py     # Phase 3a training
│   ├── train_text_grokking.py        # Phase 3b training
│   └── launch_with_dashboard.sh      # Launch script
├── data/
│   ├── DATA_SOURCES.md                # Dataset documentation
│   ├── processed/                     # Symlink to text datasets
│   └── statistics.json                # Dataset statistics
└── runs/
    ├── text_convergence_TIMESTAMP/    # Phase 3a run
    │   ├── checkpoints/
    │   │   └── BDH-text-converged90.pt
    │   ├── metrics.jsonl
    │   └── config.json
    └── text_grokking_TIMESTAMP/       # Phase 3b run
        ├── checkpoints/
        │   └── BDH-text-grokked.pt
        ├── metrics.jsonl
        └── config.json
```

## Risks and Mitigations

### Risk 1: Text-Only May Not Grok

**Problem**: Single modality might be too simple, model overfits without phase transition

**Mitigation**:
- Continue training for longer (up to 50k iterations)
- Monitor for any improvement trends
- Document "no grokking" as valid result

### Risk 2: Convergence Speed Too Fast

**Problem**: 45k samples → might converge in 1000 iterations

**Mitigation**:
- Set max_iters high enough (50k iterations)
- Save checkpoints every 500 iterations for fine-grained analysis

### Risk 3: Dataset Too Homogeneous

**Problem**: Only text → less diversity than Phase 1/2

**Mitigation**:
- Include 3 text types (arithmetic, Python, IPA)
- Verify variety within each type
- Document if results differ from multimodal

## Timeline

**Phase 3a**: 4-6 hours to 90% convergence
**Phase 3b**: 8-12 hours to grokking
**Analysis**: 2-4 hours for all checkpoints
**Total**: ~14-22 hours from start to complete analysis

**Estimated Start**: After Phase 3 design approval
**Estimated Completion**: 1 day from launch

## Notes

- This experiment provides a critical control for the multimodal hypothesis
- If text-only ALSO shows dense activation → problem is architectural
- If text-only shows sparse activation → multimodal complexity is the issue
- Either result is scientifically valuable for understanding BDH behavior

## Related Experiments

- **Phase 1**: Multimodal full convergence (baseline)
- **Phase 2**: Multimodal grokking study (ongoing)
- **Phase 3**: Text-only control (this experiment)

## Questions to Resolve Before Implementation

1. ✅ GPU assignment (cuda:0 vs cuda:1)?
2. ✅ Dashboard port (8053 vs other)?
3. ✅ Exact convergence threshold (90% = train_loss at 10% of initial)?
4. ✅ Should we include IPA text or remove entirely?
   - **Decision**: Keep IPA text, remove IPA audio
5. ✅ Cross-modal transfer criterion handling (auto-pass or remove)?
   - **Decision**: Auto-pass since single modality

---

**Awaiting Approval to Proceed to Implementation Phase**
