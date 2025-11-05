# Layered Grokking Strategy - Primitive Drilling for Neural Networks

**Date**: 2025-11-03
**Status**: Hypothesis - pending Phase 3a validation

## Core Insight: The Sentence Diagramming Analogy

Just as 3rd graders drill grammar rules until they're automatic (painful but effective), neural networks should **grok primitives at lower layers** before focusing on higher-level reasoning.

## The Problem with Uniform Convergence

**Traditional approach**:
- Measure convergence uniformly across all layers (L0-15)
- Expect similar learning rates at all levels
- Optimize for overall loss reduction

**Why this is suboptimal**:
- Primitives (L0-2) and reasoning (L4+) require different training strategies
- Lower layers need **overtraining** (grokking) for automatic competence
- Higher layers need **compositional flexibility** for reasoning
- Treating them the same wastes computational budget

---

## Three-Tier Layer Architecture

### Layer 0-2: Sensory Primitives (Should GROK)

**Layer 0** (256 constrained neurons - brainstem):
- Character recognition, phoneme detection, pixel features
- **Goal**: Perfect primitive recognition with zero ambiguity
- **Training**: Extended drilling until generalization gap < 0.05

**Layer 1**:
- Syllables, audio segments, visual features
- **Goal**: Automatic pattern composition from L0
- **Training**: Overtrain until these become reflexive

**Layer 2**:
- Word-level features, vocabulary items
- **Goal**: Stable semantic primitives
- **Training**: Grok to prevent higher layers from "thinking about words"

**Success Criteria**:
- Generalization gap collapse (train loss ≈ val loss)
- Activation sparsity (clear specialization)
- Automatic retrieval (no high-level processing required)

### Layer 3: Memory/Retrieval Layer (Should be AUTONOMIC)

**Purpose**: Automatic pattern-based retrieval of relevant past experiences
- Below conscious reasoning
- Like human episodic memory retrieval (happens without effort)
- Trained as another primitive, not high-level process

**Not active development** - noted for v2.0+ after text-only primitives proven

### Layer 4-15: Reasoning & Semantic Layers (Should CONVERGE)

**Purpose**: Abstract reasoning, cross-modal convergence, logic
- Build compositionally on grokked primitives
- Focus computational budget here after L0-3 are automatic
- **Goal**: Semantic alignment, reasoning quality, generalization

**Training**: Standard convergence after primitives stabilized

**Success Criteria**:
- Cross-modal alignment (if multimodal)
- Reasoning task performance (ARC, logic problems)
- Compositional generalization

---

## Staged Mastery Training Strategy

### Phase 1: Initial Convergence (Iterations 0-10k)
**Approach**: Standard hierarchical curriculum training
- All layers learn together
- Reach 90-95% convergence target
- Establish basic competence across all levels

**Purpose**:
- Get model into viable state
- Establish baseline performance
- Create checkpoint for Phase 2

### Phase 2: Primitive Drilling (Iterations 10k-30k)
**Approach**: 90% primitive / 10% reasoning curriculum

**Primitive-focused datasets** (90% of batches):
- Characters, syllables, simple words
- Low-level pattern recognition tasks
- Vocabulary drills
- **Expected**: Naturally activate L0-3 more than L4+

**Reasoning maintenance** (10% of batches):
- ARC puzzles, logic problems, higher-level tasks
- **Purpose**: Prevent L4+ atrophy
- Keep reasoning layers engaged but not primary focus

**Expected Outcomes**:
1. **L0-3 grok**: Generalization gap collapses, perfect primitive recognition
2. **Natural activation localization**: Primitive tasks → L0-3, reasoning tasks → L4+
3. **L4+ improvement**: With stable primitives, reasoning layers can focus on semantics

### Phase 3: Return to Full Curriculum (Iterations 30k+)
**Approach**: Resume hierarchical curriculum
- Full L0-L6 content
- Observe if reasoning improved with grokked primitives
- Measure higher-layer performance gains

**Hypothesis**: Grokked primitives free L4+ capacity for better reasoning

---

## Why Layer 0 Constraint Enables This

**The 256-neuron brainstem bottleneck creates natural stratification**:

```
Input (1024D embedding)
    ↓
Layer 0: 256 active neurons (75% masked) ← FORCED BOTTLENECK
    ↓
Layer 1: Full capacity (131k neurons)   ← Can spread
    ↓
Layers 2+: Full capacity                ← Can specialize
```

**Key benefit**:
- Primitive-level datasets **naturally** activate L0-3 more than L4+
- No manual layer-wise training required
- Architecture + data route computation appropriately

**Testable**:
- Present character task → measure activation distribution across layers
- Expect 70-80% activation in L0-2 vs 20-30% in L4+

---

## Expected Convergence Patterns by Layer

### Lower Layers (0-2): Divergence is GOOD
- Text primitives: 'a', 'b', 'c'
- Audio primitives: waveform samples
- Visual primitives: pixel values
- **These SHOULD be different** - modality-specific

**Convergence at L0 would be BAD** - means losing modality information too early

### Higher Layers (3+): Convergence is GOAL
- Abstract concepts: "cat" (independent of modality)
- Semantic relationships: "mammal", "predator", "pet"
- **These SHOULD converge** - modality-agnostic semantics

**Measurement focus**: Track convergence primarily at L4-15, not L0-2

---

## Measurement Metrics

### Primitive Grokking Score (L0-3)
Components:
1. **Generalization gap**: `|train_loss - val_loss|` (target: < 0.05)
2. **Activation sparsity**: Percentage of neurons consistently active
3. **Primitive accuracy**: Character/syllable/word recognition rate
4. **Stability**: Variance in activations across batches (low = stable)

**Score**: Weighted combination, range 0-100
- **< 60**: Not grokked, primitives still learning
- **60-80**: Partially grokked, improving
- **80-100**: Fully grokked, automatic competence

### Semantic Convergence Score (L4-15)
Components (if multimodal):
1. **Cross-modal alignment**: Representation similarity across modalities
2. **Reasoning quality**: Performance on ARC, logic, compositional tasks
3. **Transfer capability**: Can L4+ transfer patterns across domains?

**Score**: Task-dependent, measured separately from primitive grokking

### Activation Localization Test
**Method**:
1. Present pure primitive task (character recognition)
2. Measure activation magnitude per layer
3. Calculate: `activation_L0_L3 / activation_L4_L15`

**Target**: > 2.0 (primitives activate lower layers preferentially)

---

## Human Cognition Parallel

| Human Development | Neural Network Layers | Training Strategy |
|-------------------|----------------------|-------------------|
| Letter recognition (automatic) | Layer 0 primitives | Grok via drilling |
| Syllable reading (automatic) | Layer 1 composition | Grok via drilling |
| Vocabulary (automatic) | Layer 2 semantics | Grok via drilling |
| Reading comprehension | Layer 4+ reasoning | Converge after grokking |

**Key insight**: You don't "think" about letters when reading - they're automatic. Same should apply to L0-3.

---

## This IS Primitive Development

**At neural level**:
1. **Define primitives correctly** (L0 brainstem constraint)
2. **Grok primitives** (extended drilling, L0-3)
3. **Compose for reasoning** (L4+ builds on stable foundation)

**At software level** (from TRAINING_PIPELINE_ARCHITECTURE.md):
1. Define 6 core primitives (Experiment, Dataset, Pedagogy, etc.)
2. Build all features compositionally
3. Never bypass primitives

**Same pattern, different scales**:
- Software: Primitives = abstractions
- Neural: Primitives = L0-3 features
- Both: Correct foundation → compositional growth

---

## Current Status

**Phase 3a** (Active on GPU0):
- Testing: Does 256-neuron L0 constraint allow learning?
- Status: Converging (loss ~0.76-1.0 at iter 4900+)
- Next: Analyze if natural layer stratification emerged

**Phase 4** (Proposed):
- Test: Primitive drilling (90/10 curriculum) after Phase 3a converges
- Hypothesis: Induces grokking at L0-3, improves L4+ reasoning
- Decision: Pending Phase 3a completion

**Future** (v2.0+):
- Episodic Memory primitive (L3 autonomic retrieval layer)
- Cross-modal convergence (audio, visual primitives)
- Only after text-only primitive strategy validated

---

## Design Philosophy

> "Just as 3rd grade sentence diagramming was painful but created unconscious mastery of grammar, extended primitive drilling creates automatic competence at lower layers, freeing higher layers for reasoning."

**This is not YAGNI. This is informed by human cognitive development.**
