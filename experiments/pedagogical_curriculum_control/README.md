# Pedagogical Curriculum Control Experiment

**Created**: 2025-11-05
**Status**: Training in progress
**Type**: Control study (baseline for constrained architecture experiments)

---

## Research Question

**How does a BDH model learn when trained on a hierarchical pedagogical curriculum with constant primitive reinforcement and NO layer 0 constraints?**

This is the CONTROL experiment. All neural activations on layer 0 are allowed (normal training).

---

## Hypothesis

When trained with proper pedagogical structure (showing ALL possible combinations, then which are valid), the BDH model will:

1. **Naturally localize primitives**: Base primitives may self-organize to Layer 0 without architectural constraint
2. **Learn compositional rules**: Distinguish between "possible" and "valid" syllable combinations
3. **Develop efficient representations**: Model discovers organizing principles of language through contrast

**This control tests whether pedagogy alone is sufficient, or if architectural constraints (Layer 0 bottleneck) are necessary.**

---

## Experimental Design

### Model Architecture

- **12 layers** × 256 embedding dimension × 4 attention heads
- **~50.6M parameters** (2× the 6-layer baseline)
- **Layer 0 constraint**: NONE (all activations allowed - this is the control)
- Hebbian learning with sparse activation

### Pedagogical Structure

**CRITICAL: Foundation presented in EVERY iteration for constant repetition**

Every training iteration begins with a three-level primitive-to-abstraction curriculum BEFORE presenting long-form text:

#### Level 0: Complete Primitive Set (256 ASCII characters)
- All 256 ASCII characters presented in full
- Language-agnostic foundation enabling future multilingual training
- Establishes atomic building blocks for any Latin-script language
- **Constant repetition**: IDENTICAL tokens every iteration

#### Level 1: Exhaustive Combinatorial Space (18,252 combinations)
- **2-letter**: aa→zz (26² = 676 combinations)
- **3-letter**: aaa→zzz (26³ = 17,576 combinations)
- **Critical**: Presents ALL mathematically possible combinations, not just valid English syllables
- Includes nonsense combinations (e.g., "zzq", "xkw") alongside valid ones (e.g., "ing", "tion")
- **Constant repetition**: IDENTICAL tokens every iteration

#### Level 2: Corpus Vocabulary Sample (500 words)
- 500 most common words from the training corpus (Level 3-5 texts)
- Format: `word syl la bles word` (e.g., "alice ali ce alice")
- Implicitly demonstrates which Level 1 combinations are valid
- Model observes: ~1,000-2,000 of Level 1's 18,252 combinations actually appear
- **Constant repetition**: IDENTICAL tokens every iteration

#### Pedagogical Mechanism

The model observes that only ~5-10% of Level 1's 18,252 possible combinations actually appear in Level 2's words. This contrast teaches:

- **Generative capacity**: Primitives can create vast combinatorial possibilities
- **Constraint patterns**: Only a small subset is linguistically valid
- **Rule discovery**: The difference between "possible" and "acceptable" reveals organizing principles

By seeing the full mathematical space and then the constrained usage, the model learns compositional rules rather than memorizing valid combinations.

---

## ⚠️ IMPORTANT: 4-Letter Syllable Limitation

**Current Implementation**: Only 2-letter and 3-letter combinations (18,252 total)

**Known Limitation**: 4-letter syllables NOT included
- Examples of 4-letter syllables: "tion", "ough", "eigh", "ould"
- Adding 4-letter would increase to: 26⁴ = 456,976 additional combinations
- **Total with 4-letter**: 475,228 combinations

**Decision Rationale**:
- Test hypothesis cleanly with 18,252 combinations first
- Avoid confounding with 26× larger combinatorial space
- 4-letter syllables DO appear in Level 2 vocabulary and texts
- Model can still learn them through vocabulary exposure

**⚠️ If we observe issues with 4-letter syllable learning, adding 4-letter combinations to Level 1 should be tested as a follow-up experiment.**

This is noted as a potential confound if the model struggles with words containing 4+ letter syllables.

---

## Application: Long-Form Text (Levels 3-5)

After foundation (Levels 0-2), each iteration includes one complete text:

- **Level 3**: High school reading (12 texts, cycled)
  - Alice in Wonderland, The Little Prince, Flatland, etc.
- **Level 4**: Undergraduate reading (12 texts, cycled)
  - Philosophy, logic, literature
- **Level 5**: Advanced reading (24 texts, cycled)
  - Complex reasoning and argumentation

**Curriculum cycles**: 48 iterations per pass (12+12+24), cycles until convergence

---

## Training Parameters

```python
BATCH_SIZE = 1
BLOCK_SIZE = 256
LEARNING_RATE = 0.0001
MAX_ITERS = 100000
EVAL_INTERVAL = 500
SAVE_INTERVAL = 2000

# Convergence detection
CONVERGENCE_THRESHOLD = 0.05       # Loss change < 5%
CONVERGENCE_WINDOW = 500           # Over 500 iterations
CONVERGENCE_START_ITER = 5000      # Start checking at 5k
STABILITY_THRESHOLD = 0.02         # CV < 2% for stable convergence
```

### Hardware
- Single GPU (CUDA)
- Dashboard: localhost:8080 (unified multi-experiment dashboard)

---

## Expected Outcomes

### Primitive Localization
- **Question**: Do primitives naturally localize to Layer 0 without constraint?
- **Measurement**: Layer 0 activation patterns, neuron specialization
- **Comparison**: Against L0-256 bottleneck experiment

### Compositional Learning
- Model learns distinction between possible (18,252) vs. valid (~2,000) syllables
- Develops implicit rules for English phonotactics
- Can decompose/compose words systematically

### Layer Specialization
- **Layers 0-2**: Character/syllable primitives
- **Layers 3-5**: Word composition
- **Layers 6-11**: Context, narrative, reasoning

---

## Success Criteria

1. **Convergence**: Stable convergence (loss change < 5%, CV < 2%)
2. **Iterations to Convergence**: Measure training efficiency
3. **Layer Differentiation**: Distinct activation patterns per layer
4. **Syllable Recognition**: Correct handling of valid syllable combinations
5. **Compositional Ability**: Word decomposition/composition

---

## Comparison to Constrained Experiment

This control will be directly compared against **L0-256 Bottleneck Test**:

| Aspect | Control (This) | L0-256 Bottleneck |
|--------|----------------|-------------------|
| Layer 0 | All neurons can activate | Only top-256 can activate |
| Pedagogy | Identical foundation | Identical foundation |
| Dataset | Identical texts | Identical texts |
| Hypothesis | Pedagogy alone sufficient | Constraint forces localization |

**Question**: Does architectural constraint improve primitive localization, or does pedagogy handle it naturally?

---

## Data Files

### Input
- Foundation: `../../training-datasets/pedagogies/correct_foundation/foundation.txt`
  - Level 0: 256 ASCII primitives
  - Level 1: 18,252 English syllables (2-3 letters)
  - Level 2: 500 vocabulary words
- Level 3: `../../training-datasets/pedagogies/separated/level3_texts.jsonl`
- Level 4: `../../training-datasets/pedagogies/separated/level4_texts.jsonl`
- Level 5: `../../training-datasets/pedagogies/separated/level5_texts.jsonl`

### Output (per run)
- `runs/{timestamp}/config.json` - Full configuration
- `runs/{timestamp}/metrics.jsonl` - Training metrics (dashboard reads this)
- `runs/{timestamp}/checkpoints/` - Model checkpoints

---

## Dashboard Monitoring

Unified dashboard at http://localhost:8080

### Metrics Tracked
- Loss curves (overall, per-level)
- Convergence status
- Layer-wise activation statistics
- System resources (GPU, CPU, RAM)
- Curriculum level progression

### Visualizations
- Real-time loss curve
- Level progression timeline
- 3D model architecture (adapts to 12-layer model)
- Training status and convergence detection

---

## Next Steps

1. ✅ Training launched with correct foundation
2. ⏳ Monitor convergence (target: stable CV < 2%)
3. ⏳ Analyze layer specialization patterns
4. ⏳ Compare against L0-256 bottleneck experiment
5. ⏳ If 4-letter syllable issues observed, plan follow-up experiment

---

**Created**: 2025-11-05
**Experiment Type**: Control (baseline)
**Constraint**: None (all layer 0 activations allowed)
**Foundation Size**: 82KB (256 primitives + 18,252 syllables + 500 words)
**Model Parameters**: ~50.6M (12 layers × 256D × 4 heads)
