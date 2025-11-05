# Layer 0 Bottleneck Experiment (256-Neuron Constraint)

**Created**: 2025-11-05
**Status**: Training in progress
**Type**: Experimental (tests architectural constraint hypothesis)

---

## Research Question

**Does constraining Layer 0 to a 256-neuron bottleneck force the model to map the 256 base primitives (ASCII characters) to exactly 256 Layer 0 neurons, improving primitive localization?**

This is the EXPERIMENTAL condition testing architectural constraint.

---

## Hypothesis

**Primary Hypothesis**: Forcing all information through a sparse 256-neuron bottleneck at Layer 0 will:

1. **Force primitive localization**: Each of 256 ASCII primitives maps to one of top-256 most activated Layer 0 neurons
2. **Create compositional hierarchy**: Higher layers MUST compose from these 256 primitives
3. **Improve interpretability**: Clear 1:1 mapping between primitives and Layer 0 neurons
4. **Match or exceed control**: Constraint helps rather than hurts performance

**Null Hypothesis**: Bottleneck degrades performance, suggesting pedagogy alone (control) is sufficient.

---

## Experimental Design

### Model Architecture

- **12 layers** × 256 embedding dimension × 4 attention heads
- **~50.6M parameters** (identical to control)
- **Layer 0 constraint**: Top-k 256 neurons only (EXPERIMENTAL CONDITION)
- Hebbian learning with sparse activation

**Layer 0 Constraint Mechanism**:
```python
# At Layer 0 only:
topk_values, topk_indices = torch.topk(activations, k=256, dim=-1)
mask = torch.zeros_like(activations)
mask.scatter_(-1, topk_indices, 1.0)
activations = activations * mask  # Only top-256 can fire
```

**Layers 1-11**: No constraints (full activation)

### Pedagogical Structure

**IDENTICAL to control experiment - foundation presented EVERY iteration**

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

# Layer 0 constraint
layer0_constraint_enabled = True
layer0_strategy = "random"  # Top-k 256 selection per iteration
```

### Hardware
- Single GPU (CUDA)
- Dashboard: localhost:8080 (unified multi-experiment dashboard)

---

## Expected Outcomes

### Primitive Localization (Primary Outcome)
- **Hypothesis**: 256 ASCII primitives map to 256 Layer 0 neurons
- **Measurement**:
  - Which Layer 0 neurons activate for each primitive?
  - Is there a clear 1:1 mapping?
  - Do the same neurons activate consistently across iterations?

### Compositional Efficiency
- **Question**: Does bottleneck force better composition in higher layers?
- **Measurement**: Compare layer activations to control
- **Expectation**: Clearer layer specialization due to forced primitive compression

### Performance vs. Control
- **Best case**: Matches or exceeds control (bottleneck helps)
- **Expected case**: Similar performance (bottleneck doesn't hurt)
- **Worst case**: Degrades performance (bottleneck too restrictive)

---

## Success Criteria

1. **Convergence**: Stable convergence (loss change < 5%, CV < 2%)
2. **Performance**: Within 10% of control experiment's final loss
3. **Primitive Mapping**: Clear correlation between ASCII characters and Layer 0 neurons
4. **Layer Differentiation**: Distinct activation patterns per layer
5. **Interpretability**: Can identify which neurons represent which primitives

---

## Comparison to Control

This experiment is IDENTICAL to **Pedagogical Curriculum Control** except for Layer 0 constraint:

| Aspect | Control | L0-256 Bottleneck (This) |
|--------|---------|--------------------------|
| Layer 0 | **All neurons** can activate | **Only top-256** can activate |
| Layers 1-11 | Unconstrained | Unconstrained |
| Pedagogy | Identical foundation | Identical foundation |
| Dataset | Identical texts | Identical texts |
| Parameters | ~50.6M | ~50.6M |
| Architecture | 12 layers × 256D × 4 heads | 12 layers × 256D × 4 heads |

**Question**: Does architectural constraint improve primitive localization, or does pedagogy handle it naturally?

**Possible Outcomes**:
1. **Bottleneck helps**: Better primitive localization, clearer layer specialization
2. **No difference**: Pedagogy alone is sufficient, constraint unnecessary
3. **Bottleneck hurts**: Too restrictive, degrades performance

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
- Layer-wise activation statistics (especially Layer 0)
- System resources (GPU, CPU, RAM)
- Curriculum level progression

### Visualizations
- Real-time loss curve
- Level progression timeline
- 3D model architecture (adapts to 12-layer model)
- Layer 0 activation heatmap (primitive mapping)
- Training status and convergence detection

---

## Analysis Plan

### Post-Training Analysis

1. **Primitive Mapping Analysis**:
   - For each ASCII character, identify which Layer 0 neurons activate
   - Measure consistency across iterations
   - Create mapping visualization (256 primitives → 256 neurons)

2. **Comparison to Control**:
   - Loss convergence speed
   - Final loss value
   - Layer activation patterns
   - Primitive localization clarity

3. **Layer Specialization**:
   - Do higher layers show clearer specialization?
   - Does bottleneck force better compositional structure?

4. **Interpretability**:
   - Can we decode what each Layer 0 neuron represents?
   - Is there a learnable primitive codebook?

---

## Next Steps

1. ✅ Training launched with correct foundation
2. ⏳ Monitor convergence (target: stable CV < 2%)
3. ⏳ Analyze Layer 0 primitive mapping
4. ⏳ Compare against control experiment
5. ⏳ If 4-letter syllable issues observed, plan follow-up experiment
6. ⏳ Publish results comparing constrained vs. unconstrained

---

**Created**: 2025-11-05
**Experiment Type**: Experimental (Layer 0 bottleneck)
**Constraint**: Top-k 256 neurons at Layer 0 only
**Foundation Size**: 82KB (256 primitives + 18,252 syllables + 500 words)
**Model Parameters**: ~50.6M (12 layers × 256D × 4 heads)
