# Hypothesis: Dormant Neuron Activation During Backpropagation

**Date:** November 1, 2025
**Status:** Proposed for next experiment
**Based on:** Primitive analysis of 6-layer × 256-neuron model

---

## 🎯 Core Hypothesis

**Can backpropagation activate dormant neurons and form new functional connections during training?**

Specifically:
- If we provide massive overcapacity (512 neurons but only 60-200 primitives needed)
- Do the unused neurons remain dormant throughout training?
- Or does backprop "wake them up" and recruit them into functional pathways?

---

## 📊 Empirical Basis

From primitive analysis of current 6-layer × 256-neuron model (`balanced_20251101_084732`):

### Observed Primitive Counts (95% variance threshold)

```
Layer 0:  60/256 primitives  (23% utilization) → 196 unused neurons
Layer 1: 129/256 primitives  (50% utilization) → 127 unused neurons
Layer 2: 158/256 primitives  (62% utilization) →  98 unused neurons
Layer 3: 171/256 primitives  (67% utilization) →  85 unused neurons
Layer 4: 176/256 primitives  (69% utilization) →  80 unused neurons
Layer 5: 175/256 primitives  (68% utilization) →  81 unused neurons

Average: 145/256 primitives (57% utilization)
```

### Key Pattern Discovery

- **Early layers are sparse**: Layer 0 only needs 60 dimensions
- **Deeper layers are denser**: Layers 3-5 need 171-176 primitives
- **Clear gradient**: Representational complexity increases ~2.9× from input to deep layers

---

## 🧪 Proposed Experimental Design

### Architecture

**Primary: 12 layers × 512 neurons per layer**

```python
BDHConfig(
    vocab_size=256,
    n_embd=512,      # 2× current (256 → 512)
    n_layer=12,      # 2× current (6 → 12)
    n_head=8,        # Scale proportionally (4 → 8)
)

Total parameters: ~97M (vs current 25.3M)
Calculation: 12 layers × (4 × 512² attn + 4 × 512² MLP) ≈ 97M
```

**Control (optional): 12 layers × 256 neurons**
- Isolates depth scaling from width scaling
- Parameters: ~25M (comparable to current 6×256 model)
- Tests: Does depth alone increase primitive count, or do we need width?

### Expected Primitive Distribution (Projected)

Based on observed 6-layer pattern, extrapolating to 12 layers:

```
Layer 0-1:   ~60-80  primitives  →  432-452 dormant neurons (84-88% unused)
Layer 2-3:   ~120-160 primitives  →  352-392 dormant neurons (69-77% unused)
Layer 4-6:   ~170-200 primitives  →  312-342 dormant neurons (61-67% unused)
Layer 7-9:   ~200-230 primitives  →  282-312 dormant neurons (55-61% unused)
Layer 10-11: ~220-250 primitives  →  262-292 dormant neurons (51-57% unused)
```

**Critical Test Case: Layer 0**
- Expected: ~60 active primitives
- Provided: 512 neurons
- **452 dormant neurons** available for recruitment

---

## 🔬 Hypotheses to Test

### Hypothesis 1: Dynamic Primitive Recruitment

**H1a (Null):** Primitive count remains constant throughout training
- Layer 0 starts with 60 primitives, ends with 60 primitives
- Dormant neurons (452) never activate

**H1b (Alternative):** Primitive count increases as training progresses
- Layer 0 starts with 60 primitives, grows to 80-120 by 4k iterations
- Backprop recruits dormant neurons to encode new representational dimensions

**Measurement:**
- Run PCA analysis at checkpoints: 0, 500, 1k, 2k, 3k, 4k iterations
- Track `primitives_90`, `primitives_95`, `primitives_99` per layer
- Count neurons with `max_activation > threshold` at each checkpoint
- **Statistical validation**: Run analysis 5 times with different random samples to estimate measurement variance
- **Significance test**: Primitive count increase > 2× measurement std dev to claim growth
- **Null baseline**: Compare to random network (untrained init) to establish floor

---

### Hypothesis 2: Depth-Dependent Primitive Scaling

**H2a (Linear Scaling):** Primitives scale linearly with depth
- 6 layers: 60 → 175 (2.9× increase)
- 12 layers: 60 → 350 (proportional doubling)

**H2b (Sublinear Scaling):** Primitives saturate before final layer
- 6 layers: 60 → 175
- 12 layers: 60 → 220-250 (only 3.7-4.2× increase)

**H2c (Superlinear Scaling):** Deep layers develop richer compositions
- 12 layers enable hierarchical primitives
- Deep layers could develop 300-400+ primitives

**Measurement:**
- Compare primitive counts across all 12 layers
- Plot primitive count vs layer depth
- Fit curve to determine scaling law

---

### Hypothesis 3: Functional Connection Formation

**H3a (Null):** Connections are set at initialization
- Neurons with low initial |W| remain low throughout training
- No "dormant → active" transitions

**H3b (Alternative):** Backprop creates new functional pathways
- L0 neurons with |W_init| ≈ 0 can develop |W_final| >> 0
- New L0 → L1 connections form during training

**Measurement:**
- Track weight magnitude distributions at each checkpoint
- Count connections with |W| > 0.1 per layer pair
- Identify neurons that "wake up": |W_init| < 0.01 → |W_4k| > 0.1
- Measure functional connectivity: which neurons actually participate in computation

---

## 📐 Mathematical Framework

### Primitive Count Definition

Using PCA on layer activations sampled from diverse inputs:

```
primitives_95 = argmax_k(cumsum(explained_variance) >= 0.95)
effective_rank = exp(-sum(p_i * log(p_i)))  where p_i = explained_variance_i
intrinsic_dim = count(singular_values > 0.01 * σ_max)
```

### Neuron Activation Threshold

Define neuron as "active" if:
```
max_activation_across_samples > percentile(all_activations, 10)
```

### Connection Strength

Define connection W[i→j] as "functional" if:
```
|W[i,j]| > 0.1 * max(|W[:, j]|)
```

---

## 🎯 Success Criteria

### Strong Evidence for Dormant Recruitment

1. **Primitive growth**: Layer 0 primitives increase from 60 → 100+ by 4k iters
2. **Neuron activation**: 20%+ of dormant neurons activate during training
3. **Connection formation**: 15%+ of initially-weak connections become functional

### Moderate Evidence

1. Primitive growth: 60 → 70-80 (modest increase)
2. Neuron activation: 5-20% of dormant neurons activate
3. Connection formation: 5-15% strengthen

### Null Result

1. Primitive count stable (60 ± 5 throughout training)
2. Neuron activation: <5% change
3. Connection formation: <5% strengthen

---

## 🔧 Implementation Requirements

### Training Instrumentation

Add to training loop (`train_balanced.py`):

```python
# Every 500 iterations:
if iteration % 500 == 0:
    # 1. Run primitive analysis
    primitives_per_layer = analyze_primitives(model, sample_data)

    # 2. Track neuron activation
    active_neurons = count_active_neurons(model, threshold=0.1)

    # 3. Measure connection strengths
    connection_stats = analyze_connections(model.state_dict())

    # 4. Log to history
    history['primitive_evolution'].append({
        'iteration': iteration,
        'primitives_90': primitives_per_layer['90'],
        'primitives_95': primitives_per_layer['95'],
        'effective_rank': primitives_per_layer['effective_rank'],
        'active_neurons': active_neurons,
        'functional_connections': connection_stats,
    })
```

### Data Requirements

**Primitive Analysis Sampling:**
- Sample 1000+ diverse activation patterns per checkpoint
- Use 4 domains: MATH, ARC, logic_reasoning, MBPP
- 256-token sequences, random positions
- Run 5 independent samples to quantify measurement noise

**Dataset Expansion (from current 4 domains → 6 domains):**

Current training data:
- MATH (257MB, 11.5k problems)
- ARC (371KB, 800 problems)
- logic_reasoning (1.4MB, varied)
- MBPP (8.7MB, 974 code problems)

**New additions:**
1. **Wikipedia Science** (~500MB raw → ~150MB processed):
   - Categories: Physics, Mathematics, Computer Science
   - Extract: Article text, remove tables/infoboxes
   - Target: ~50MB per category = 150MB total

2. **Project Gutenberg Philosophy** (~200MB processed):
   - Classic logic texts: Aristotle, Russell, Frege, Kant
   - Modern analytic philosophy: Quine, Kripke, Lewis
   - ~30-40 full books, deduplicated

**Total expanded dataset: ~650MB training data**

### Computational Cost

**Primitive Analysis (based on actual measurements):**
- Single run (1000 samples): ~5-7 minutes on RTX 4090
- 5 runs for statistical validation: ~30-35 minutes per checkpoint
- 9 checkpoints total: ~270-315 minutes (~5 hours)

**Training:**
- 97M parameter model: ~4-6 hours for 4k iterations (scaled from 25.3M baseline)
- Checkpointing overhead: ~10 minutes

**Total experiment time:**
- Training + analysis: ~9-11 hours
- Can run analysis async during training for some checkpoints

**Feasibility:** Single overnight run on RTX 4090

---

## 📊 Expected Visualizations

### 1. Primitive Evolution Timeline

Line chart showing primitives_95 vs iteration for each layer:
- X-axis: Iteration (0, 500, 1k, ..., 4k)
- Y-axis: Primitive count
- 12 colored lines (one per layer)
- Horizontal reference line at 512 (neuron capacity)

### 2. Neuron Activation Heatmap

Heatmap showing which neurons activate over time:
- Rows: Neurons (512 per layer)
- Columns: Checkpoints (0, 500, 1k, ..., 4k)
- Color: Activation magnitude
- Expected: Bright rows (active from start), dark rows (dormant), rows that brighten (recruited)

### 3. Connection Formation Matrix

Per layer-pair, show |W| distribution evolution:
- Compare histograms at 0 vs 4k iterations
- Highlight "wake up" events: low → high |W|
- Count new functional connections

### 4. Depth vs Primitives Scaling

Scatter plot with fitted curve:
- X-axis: Layer depth (0-11)
- Y-axis: Primitive count
- Points at each checkpoint (color-coded by iteration)
- Fit power law / logarithmic curve

---

## 🤔 Theoretical Implications

### If Primitives Are Static (H1a)

**Interpretation:**
- Network architecture determines representational capacity at initialization
- Primitives are "allocated" early and remain fixed
- Overcapacity is truly wasted

**Design implication:**
- Should precisely match neuron count to expected primitive count
- No benefit to overcapacity

### If Primitives Grow (H1b)

**Interpretation:**
- Backprop dynamically discovers new representational dimensions
- Dormant neurons serve as a "reservoir" for learning
- Overcapacity enables flexibility and exploration

**Design implication:**
- Overcapacity is beneficial early in training
- Could prune after primitives stabilize (lottery ticket hypothesis connection!)
- Two-stage: train with overcapacity, prune for inference

---

## 🔗 Connections to Existing Research

### Lottery Ticket Hypothesis (Frankle & Carbin, 2019)

- **Their finding:** Sparse subnetworks exist at initialization that train to full performance
- **Our question:** Are those subnetworks fixed, or does backprop recruit from a larger pool?
- **Test:** If H3b holds (connection formation), suggests lottery tickets aren't purely initialization

### Neural Tangent Kernel Theory (Jacot et al., 2018)

- **Their model:** Infinite-width networks remain close to initialization
- **Our setup:** Finite-width (512) with measured primitives
- **Test:** If primitives grow significantly, suggests finite-width networks explore beyond NTK regime

### Grokking (Power et al., 2022)

- **Their finding:** Sudden generalization long after overfitting training data
- **Possible mechanism:** Dormant neurons activate to find compositional solutions?
- **Test:** Track primitive evolution during extended training

---

## 🚨 Confounds and Alternative Explanations

### Confound 1: Task Learning vs Neuron Recruitment

**Problem:** Primitive count might increase simply because the model learns the task better, not because it recruits dormant neurons.

**Control:**
- Compare primitive evolution in 12×512 (overcapacity) vs 12×256 (matched capacity)
- If both show growth, it's task learning
- If only 12×512 shows growth, it's neuron recruitment

### Confound 2: Measurement Noise

**Problem:** PCA on stochastic activations has inherent variance.

**Mitigation:**
- Run 5 independent measurements per checkpoint
- Require growth > 2× std dev for significance
- Compare to untrained random init baseline

### Confound 3: Optimizer Artifacts

**Problem:** Maybe Adam's momentum "wakes up" neurons artificially, not learning.

**Test:**
- Save initial weights at iter 0
- Train small comparison model with SGD (no momentum)
- If SGD also shows growth, it's real learning signal

### Alternative Explanation: Polysemanticity

**Observation:** Maybe neurons aren't "dormant" - they're polysemantic (encoding multiple concepts).

**Test:**
- Analyze neuron selectivity (what inputs maximally activate each neuron)
- If neurons become MORE selective over time = recruitment
- If neurons become MORE polysemantic = different mechanism

---

## 📋 Experimental Protocol

### Phase 1: Baseline Measurement (Completed)

✅ Analyze 6-layer × 256-neuron model
✅ Establish primitive count baseline
✅ Identify scaling pattern (60 → 175)

### Phase 2: Scaled Architecture (Proposed)

1. Create 12-layer × 512-neuron config
2. Add primitive tracking to training loop
3. Expand dataset (Wikipedia sciences, Gutenberg philosophy/physics)
4. Train for 4k iterations with checkpoints every 500 iters
5. Run primitive analysis at each checkpoint

### Phase 3: Analysis

1. Plot primitive evolution per layer
2. Identify dormant neuron activation events
3. Measure connection formation statistics
4. Generate comprehensive report with visualizations
5. Compare to H1a/H1b/H2a/H2b/H2c/H3a/H3b predictions

---

## 💰 Resource Requirements

**Compute:**
- GPU: 1× RTX 4090 or equivalent
- Training time: 2-3 hours (4k iterations)
- Analysis overhead: +27 minutes (9 checkpoints × 3 min)
- Total: ~3-3.5 hours

**Storage:**
- Model checkpoints: 9 × ~80MB = 720MB
- Primitive analysis data: 9 × ~5MB = 45MB
- Activation samples: ~500MB
- Total: ~1.3GB

**Memory:**
- Model: 97M params × 4 bytes = 388MB
- Batch: 16 × 256 tokens × 512 dim × 4 bytes = 8MB
- Activations (12 layers): ~120MB
- Optimizer state (Adam): 2× params = 776MB
- **Total GPU memory: ~1.3GB** (easily fits on 24GB card)
- Peak during primitive analysis: ~3GB (5 PCA runs in parallel)

---

## 🎲 Decision Tree for Result Interpretation

### If 12×512 shows primitive growth but 12×256 does not:
→ **Conclusion:** Neuron recruitment confirmed (overcapacity enables learning)
→ **Next:** Test with 12×384 to find optimal width

### If both 12×512 and 12×256 show growth:
→ **Conclusion:** Task learning, not recruitment (depth enables richer representations)
→ **Next:** Analyze what these new primitives represent (feature visualization)

### If neither shows growth:
→ **Conclusion:** Primitives are fixed at initialization
→ **Next:** Test lottery ticket hypothesis (train sparse, prune)

### If growth correlates with training loss decrease:
→ **Possible confound:** Task learning artifact
→ **Control:** Measure primitives on held-out validation data

### If growth stops mid-training:
→ **Interesting!** Primitives saturate even with overcapacity
→ **Implication:** There's a "natural" dimensionality for this task

---

## ✅ Next Steps (When Current Experiment Completes)

**Phase 1: Data Preparation** (1-2 days)
1. Download Wikipedia science articles (Physics, Math, CS)
2. Download Project Gutenberg philosophy books
3. Process and deduplicate (~650MB total)
4. Split train/test and prepare UTF-8 encoding

**Phase 2: Implementation** (1 day)
1. Create 12×512 architecture config (BDHConfig)
2. Implement primitive tracking in training loop
3. Add statistical validation (5-run averaging)
4. Test instrumentation on small model first

**Phase 3: Execution** (overnight run)
1. Train 12×512 model for 4k iterations
2. Run primitive analysis at 9 checkpoints
3. Save all intermediate data for post-hoc analysis

**Phase 4: Analysis** (1-2 days)
1. Generate primitive evolution visualizations
2. Statistical significance tests
3. Compare to null baselines
4. Write comprehensive report with findings

---

**Status:** Documented and ready for future implementation
**Priority:** High - run after current validation completes
**Estimated total time:** 3-5 days (prep + run + analysis)
**Blocking dependency:** Current validation must complete first
