# BDH_Philosophy_Conversational_POC

**Experiment Type**: Proof of Concept
**Created**: 2025-11-08
**Status**: ⚠️ **SUPERSEDED BY v3** - Used incorrect architecture (12×1024D instead of default 6×256D)

---

## ⚠️ SUPERSEDED NOTICE

**This experiment used WRONG architecture:**
- Used: 12 layers × 1024D × 8 heads (~403M params)
- Should have used: 6 layers × 256D × 4 heads (~25M params - default BDH)
- Created N=16,384 internal dimension (vs default N=8,192)
- Caused cognitive thrashing during inference (memory stepping pattern)
- Made batch_size > 1 impossible due to OOM

**Superseded by**: `BDH_Philosophy_Conversational_POC_v3/`
- Uses correct default architecture
- Tests batch_size effects properly
- Includes Hebbian metrics and BDH-specific convergence

**Findings preserved for reference, but architecture invalidates direct comparisons.**

---

---

## Run 1 Results (LR=1e-4) - COMPLETED 2025-11-09

**Training Completed**: 58,593 iterations (13 hours)
**Learning Rate**: 1e-4 (constant, no decay)

### Final Metrics
- **Loss**: 1.0078
- **Accuracy**: 68.8%
- **Perplexity**: 2.74
- **Encoder Norm**: 336.9 (high synaptic strength)
- **Decoder Norm**: 314.0

### Key Findings

**✅ Strong Learning Capability**:
- Achieved **86.3% accuracy peaks** (iteration 51,300)
- Proves model can learn complex philosophical/technical patterns
- Much better than pedagogical experiments (46% plateau)

**❌ Unstable Convergence**:
- **Massive volatility throughout training**: Loss swings 0.59-1.71 in final 50 iterations
- Accuracy oscillates 57.8% - 80.9% even at end
- Never stabilized despite 58K iterations
- Hebbian norms kept growing (336 encoder vs ~240 initial)

**Conclusion**: LR=1e-4 is **too high** for this architecture/data combination. Model learned strong representations (86% peaks prove capability) but couldn't converge due to constant high learning rate causing continuous oscillation.

### Next Step: Run 2 with LR=5e-5

Based on Run 1 results, testing **LR=5e-5** (50% reduction):
- Hypothesis: Lower LR will allow model to converge while maintaining learning capability
- Expected: Slower initial progress, but stable convergence to 75-80% accuracy
- If successful: Establishes stable baseline for v3/v4 continuation experiments

---

## Run 2 Configuration (LR=5e-5) - IN PROGRESS

**Learning Rate**: 5e-5 (constant, 50% lower than Run 1)
**Everything else identical**: Same data, architecture, training duration

### Hypothesis

Run 1 proved the model CAN learn (86% peak accuracy) but couldn't stabilize due to LR=1e-4 being too high.

**Run 2 Prediction**: LR=5e-5 will:
1. **Slower initial learning** - may take 10-15K iterations to reach 70% (vs 5-10K in Run 1)
2. **Stable convergence** - volatility <0.3 in final iterations (vs 1.1 in Run 1)
3. **Final accuracy 75-80%** - stable, not oscillating

### Success Criteria

**Primary**: Volatility reduction
- ✅ Success: Final 50 iterations loss range <0.5 (vs 1.1 in Run 1)
- ✅ Success: Accuracy stays within ±5% range in final 10K iterations
- ❌ Failure: Volatility remains >0.8 (suggests deeper issue than just LR)

**Secondary**: Convergence quality
- ✅ Best: Accuracy reaches 80%+ and STAYS there
- ✅ Good: Accuracy reaches 75%+ with <10% oscillation
- ⚠️ Moderate: Accuracy 70%+ but still oscillating
- ❌ Poor: Never exceeds 70% or keeps crashing

### Why This Matters

**If Run 2 succeeds** (stable convergence):
- ✅ Proves architecture is sound
- ✅ Establishes baseline for v3/v4 tests
- ✅ Shows proper LR is critical (standard ML practice)

**If Run 2 fails** (still unstable):
- ⚠️ Suggests architecture or Hebbian learning has fundamental instability
- ⚠️ May need Layer 0 constraint (like pedagogical experiments)
- ⚠️ Or different training approach entirely

---

## Research Question

**Can conversational reasoning about abstract concepts drive iteration-depth specialization in BDH through natural data complexity and Hebbian self-organization, without pedagogical staging or architectural constraints?**

---

## Hypothesis

**Primary Hypothesis**: Pairing classical philosophical texts with modern conversational discussions will cause iteration-depth specialization to emerge naturally:

1. **Early iterations (0-2)**: Extract character and word primitives (shared across all content)
2. **Mid iterations (4-7)**: Extract conceptual relationships and semantic patterns
3. **Deep iterations (7-9)**: Extract philosophical concepts (justice, causation, proof, virtue)
4. **Final iterations (10-12)**: Extract argumentative structure and discourse patterns

**This emergence occurs WITHOUT**:
- Pedagogical curriculum staging (no "characters then syllables then words")
- Architectural constraints on specific iterations
- Separate parameters per iteration (BDH uses shared encoder/decoder)

**This emergence occurs BECAUSE**:
- Natural philosophical text contains inherent hierarchical complexity
- Conversational grounding provides cross-context validation of concepts
- Hebbian learning strengthens co-activation patterns at different iteration depths
- Residual accumulation creates different input properties at each iteration

---

## Background: Why This Experiment Matters

### The Pedagogical Failure

Three previous experiments all used "tight pedagogy" (characters → syllables → words → sentences):
- **BDH_Paper_256-L0**: Plateaued at 46K iterations
- **BDH_Paper_85-Control**: Plateaued at 27K iterations
- **BDH_Paper_85-L0**: Plateaued at 20K iterations, poor inference quality

**Common pattern**: All learned repetitive patterns but failed to generalize. Inference was disappointing - models could not generate coherent text beyond trained patterns.

**Root cause identified**: Pedagogical curricula are fundamentally misconceived for pure language models.

### The Critical Insight

**User's realization**: "Pedagogy works with humans because humans have multiple sensory inputs and don't try to learn to read before they can speak. The alphabet is presented to children as something they add to concepts they already know."

**BDH has no sensory grounding**. Teaching it "a b c" before giving it meaningful text is like teaching a blind person colors by showing them the color wheel.

**Solution**: Natural text contains distributional semantics. "Justice" gets meaning from appearing with: fair, law, court, virtue, ethics, Socrates, debate, rights. The network can learn concepts from co-occurrence patterns, contrast, and compositional structure.

### Why Philosophy + Conversation

**Philosophical discussions are explicitly about concept formation**:
- "What IS justice?" → Definition and distinction
- "Does free will exist?" → Examining concept boundaries
- "How do we know?" → Meta-cognitive reasoning

**Conversations provide grounding**:
- Socrates: "What is piety?"
- Euthyphro: "Piety is what the gods love"
- Socrates: "But the gods disagree - is the same act both pious and impious?"
- **This is literal concept refinement through dialogue**

**Stack Exchange provides modern validation**:
- Classical text: Plato discusses justice in *Republic*
- Modern thread: "Is Thrasymachus right that justice is the advantage of the stronger?"
- Network sees SAME concept across 2400-year gap
- Hebbian learning strengthens neurons that activate for "justice" in both contexts

---

## Architecture: Understanding BDH Correctly

**⚠️ CRITICAL**: BDH is NOT a Transformer. See `TRANSFORMER_VS_BDH.md` for full details.

### Key Architectural Facts

**Shared Parameters, Iterative Application**:
```python
# BDH has ONE encoder, ONE decoder, ONE attention module
self.encoder = nn.Parameter(...)  # Shared across ALL iterations
self.decoder = nn.Parameter(...)  # Shared across ALL iterations
self.attn = Attention(...)        # Shared across ALL iterations

# "Layers" are iterations through the same transformation
for iteration in range(n_layer):  # n_layer=12
    x_sparse = ReLU(x @ self.encoder)     # Same encoder
    y = self.attention(x_sparse)          # Same attention
    xy = x_sparse * y                     # Hebbian product
    output = xy @ self.decoder            # Same decoder
    x = x + output                        # Residual accumulation
```

**Why "Iteration" not "Layer"**:
- Transformers: Each layer has separate parameters (can freeze Layer 0, train Layer 1 independently)
- BDH: All iterations share parameters (cannot freeze iterations independently)

**Why Specialization Still Emerges**:
- Iteration 0 sees: Raw character embeddings
- Iteration 1 sees: Raw embeddings + iteration 0 output (richer input)
- Iteration 7 sees: Raw embeddings + 6 iterations of accumulated processing (very rich)
- SAME encoder applied to DIFFERENT inputs → different patterns detected

**Hebbian Learning Creates Depth-Specific Strengthening**:
- Neurons useful for character patterns strengthen when activated early (iterations 0-2)
- Neurons useful for concept patterns strengthen when activated mid-depth (iterations 6-8)
- The attention matrix (Hebbian state) IS the learned specialization

### Block Size vs Context

**Common misconception**: block_size is BDH's "context window" like in Transformers

**Reality**:
- block_size=256 is the **training batch size** (characters per gradient update)
- BDH has **recurrent state** that persists across unlimited sequence length
- Hebbian attention state maintains information across entire document

**Why this matters**:
- Transformers with block_size=256: Can only see 256 tokens, NO memory of earlier tokens
- BDH with block_size=256: Processes 256 chars per training step, but Hebbian state remembers EVERYTHING

**We use block_size=256 for speed** (~5 hours training) not because it limits capability.

---

## Experimental Design

### Model Configuration

```python
{
    "n_embd": 1024,        # Embedding dimension
    "n_layer": 12,         # 12 iterations through shared encoder
    "n_head": 8,           # Dimensional partitions (not parallel specialists)
    "vocab_size": 256,     # Byte-level (character) encoding
    "layer0_topk": None    # NO constraint - test natural emergence
}
```

**Total parameters**: ~403M (same shared encoder/decoder used 12 times)

### Training Configuration

```python
{
    "batch_size": 1,
    "block_size": 256,     # Optimized for training speed
    "learning_rate": 1e-4,
    "max_iters": 58593,    # 15M chars / 256 = 58,593 iterations
    "device": "cuda:0"
}
```

**Estimated training time**: ~5 hours (vs ~19 hours for block_size=1024)

### Dataset Composition (15M characters total)

**Classical Philosophical Texts** (3.75M chars, 25%):
- Plato: *Republic* Book I, *Euthyphro*, *Apology* (~1.5M chars)
- Aristotle: *Nicomachean Ethics* excerpts (~1M chars)
- Descartes: *Meditations* (~0.5M chars)
- Euclid: *Elements* Book I (geometry proofs) (~0.75M chars)

**Computer Science Stack Exchange** (11.25M chars, 75%):
- CS Stack Exchange: Quality-filtered discussions (title ≥20 chars, body ≥100 chars)
- Source: `habedi/stack-exchange-dataset` (cs.csv subset)
- Topics: Algorithms, data structures, theory, systems, programming

**Interleaving Pattern**:
```
[Plato: Socrates asks "What is piety?", 600 chars]
[CS SE: Algorithm complexity discussion, 400 chars]
[CS SE: Data structure design, 400 chars]
[CS SE: Computational theory, 400 chars]
[Aristotle: Definition of virtue, 700 chars]
[CS SE: Systems architecture, 400 chars]
...
```

**Why interleaving works for BDH**:
- Network sees abstract reasoning in classical philosophy → certain neurons activate
- Network sees abstract reasoning in CS discussions → SAME neurons activate
- Hebbian learning strengthens co-activation: `xy_sparse = x_sparse * y_sparse`
- After many examples, abstract reasoning patterns become stable representations
- Pattern: 1 classical chunk → 3 CS chunks (75/25 ratio)

### Quality Filtering

**Computer Science Stack Exchange**:
- Question title ≥ 20 characters (filters low-effort questions)
- Question body ≥ 100 characters (ensures substantive content)
- All questions from CS SE dataset (pre-vetted by community)

---

## Success Criteria

### Primary Success (Hypothesis Confirmed)

**1. No Plateau** (unlike pedagogical experiments):
- Loss continues decreasing at iteration 50K
- No stagnation at 15-20K like tight pedagogy

**2. Iteration-Depth Specialization Emerges**:
- **Early iterations (0-2)**: Low activation magnitude (sparse encoding)
- **Mid iterations (4-7)**: Higher activation on philosophical text vs simple text
- **Late iterations (9-11)**: Activation correlates with argument complexity

**3. Hebbian Strengthening Observable**:
- Attention state matrix shows increased co-activation for concept pairs
- Different strengthening patterns at different iteration depths
- Concept neurons (e.g., "justice", "proof") show cross-context activation

**4. Generation Quality Improved**:
- Can complete philosophical sentences coherently
- Uses philosophical terms appropriately
- Better than pedagogical experiments' rote memorization

**5. Recurrent Memory Functioning**:
- Can reference concepts from earlier in sequence
- Hebbian state maintains long-range dependencies
- Works despite block_size=256 (proves recurrent state persists)

### Partial Success

- ⚠️ Specialization emerges but weakly differentiated
- ⚠️ Loss decreases but slowly after 30K
- ⚠️ Generation coherent but not concept-consistent

### Failure (Back to Drawing Board)

- ❌ Plateaus at 20K like pedagogical experiments
- ❌ No iteration-depth differentiation observed
- ❌ Generation quality no better than pedagogical
- ❌ Hebbian state doesn't show concept strengthening

---

## Metrics to Track

### Per-Iteration Metrics (Critical for BDH)

```python
{
    "iteration_0_activation_mean": ...,
    "iteration_0_activation_max": ...,
    "iteration_6_activation_mean": ...,
    "iteration_6_activation_max": ...,
    "iteration_11_activation_mean": ...,
    "iteration_11_activation_max": ...,
}
```

### Hebbian State Metrics

```python
{
    "hebbian_state_norm": ...,      # Overall attention matrix strength
    "hebbian_state_sparsity": ...,  # How sparse is learned state?
    "hebbian_learning_pct": ...,    # % of updates from Hebbian vs gradient
}
```

### Training Metrics

```python
{
    "train_loss": ...,
    "train_accuracy": ...,
    "perplexity": ...,
    "gradient_norm": ...,
}
```

### Comparison Metrics

- Compare iteration activation profiles on philosophical vs simple text
- Track which iterations activate for different concept types
- Monitor Hebbian strengthening over training time

---

## Expected Timeline

**Dataset Preparation**: 4-5 hours
- Download Stack Exchange datasets
- Download classical texts from Gutenberg
- Filter Reddit discussions
- Build interleaved dataset structure

**Training**: ~5 hours
- Launch in screen session
- Monitor first 1000 iterations
- Let run to completion (~58K iterations)

**Evaluation**: 2-3 hours
- Analyze iteration-depth specialization
- Check Hebbian strengthening patterns
- Test generation quality
- Compare to pedagogical baselines

**Total**: ~12 hours from start to results

---

## Comparison to Previous Experiments

### BDH_Paper_85-L0 (Tight Pedagogy)

**Configuration**:
- 85-neuron Layer 0 constraint
- Tight pedagogical curriculum (chars → syllables → words)
- block_size=256, max_iters=100K

**Results**:
- Plateaued at ~20K iterations
- Loss: 0.23 (minimal improvement after 20K)
- Accuracy: 91% (oscillating, not improving)
- **Inference quality**: Poor - rote memorization, no generalization

**Why it failed**: Curriculum too shallow, no semantic content

### BDH_Philosophy_Conversational_POC (This Experiment)

**Configuration**:
- NO architectural constraints
- Natural philosophical text + conversations
- block_size=256, max_iters=58K

**Expected differences**:
- ✅ No plateau - continues learning from complex data
- ✅ Iteration-depth specialization emerges naturally
- ✅ Better inference - learned actual concepts, not patterns
- ✅ Hebbian state shows concept strengthening

**Key test**: Does natural data complexity drive self-organization WITHOUT pedagogy?

---

## Next Steps Based on Results

### If Successful

**Scale Up**:
- Increase dataset to 50M characters
- Train for 200K iterations (~20 hours)
- Add more diverse philosophical sources
- Test on held-out philosophical texts

**Then Test**:
- Does larger block_size improve? (Try 1024 or 4096)
- Does iteration count matter? (Try n_layer=16 or n_layer=24)
- Can we probe for specific concept neurons?

### If Failed

**Diagnose**:
- Which metric failed? (Plateau? No specialization? Poor generation?)
- Is dataset composition wrong? (Too much SE, not enough classical?)
- Is interleaving frequency wrong?
- Do we need more iterations?

**Iterate**:
- Adjust dataset composition
- Try different interleaving ratios
- Test with smaller model (faster iteration)

---

## Files

```
BDH_Philosophy_Conversational_POC/
├── README.md                    # This file
├── EXPERIMENT_NOTES.md          # Implementation log
├── code/
│   ├── train.py                 # Training script
│   └── build_dataset.py         # Dataset construction
├── data/
│   ├── classical_texts/         # Plato, Aristotle, Euclid, Descartes
│   ├── stack_exchange/          # Philosophy + Math SE
│   ├── reddit/                  # Filtered discussions
│   └── interleaved_15M.txt      # Final training dataset
└── runs/
    └── {timestamp}/
        ├── metrics.jsonl        # Per-iteration metrics
        ├── config.json          # Full configuration
        └── checkpoints/         # Model checkpoints
```

---

## References

- **TRANSFORMER_VS_BDH.md**: Critical architectural differences
- **BDH Paper**: [arXiv:2509.26507](https://doi.org/10.48550/arXiv.2509.26507)
- Previous experiments: `BDH_Paper_85-L0/`, `BDH_Paper_85-Control/`

---

**Last Updated**: 2025-11-08
**Status**: Dataset preparation in progress
