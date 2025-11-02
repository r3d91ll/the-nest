# Phase 1: Multimodal Primitive Convergence Experiment

**Experiment ID**: `multimodal_convergence_1M`
**Date**: November 1, 2025
**Architecture**: 16×1024 BDH (~71M parameters)
**Status**: Design Complete, Ready for Implementation

---

## Research Hypothesis

**Primary Question**: At which layer do text, audio, and image modalities converge to shared semantic primitives?

**Hypothesis**: Modalities will converge at **L2-L3** through cross-modal binding.

**Alternative Hypotheses**:
- Convergence at L4-L5 (requires more abstraction)
- Convergence at L0-L1 (low-level features align)
- No convergence with 1M tokens (insufficient data)

**This is an empirical test - we don't know the answer!**

---

## Experimental Design Philosophy

### Human Learning Analogy

Children learn multimodal concepts by experiencing them simultaneously:
- **See** a dog (visual primitives)
- **Hear** "dog" spoken (phonetic primitives)
- **Read** "dog" written (character primitives)
- **All connect to the same L2-L3 concept**

Our training data replicates this: maximum variety of modality combinations to give the model every opportunity to discover cross-modal connections.

### Strategy: Wide Coverage, Not Deep Repetition

**Goal**: Establish primitive connections with minimal data
- **1M tokens total** - proof-of-concept scale
- **Maximum variety** - all modality combinations
- **Train to convergence** - stop when alignment achieved
- **Extra data → fine-tuning** - improve performance after validation

**Rationale**: Once connections established at L2-L3, additional data improves performance without requiring more data for initial binding.

---

## Dataset Composition (1M Tokens)

### All Modality Combinations

```
Combination           | Tokens  | % of Total | Purpose
----------------------|---------|------------|---------------------------
Text-only             | 400K    | 40%        | Semantic foundation
Image + Text          | 250K    | 25%        | Visual grounding
Audio + Text          | 250K    | 25%        | Phonetic grounding
Audio + Image         | 50K     | 5%         | Cross-modal (no text)
Image + Audio + Text  | 50K     | 5%         | Direct triple alignment
----------------------|---------|------------|---------------------------
TOTAL                 | 1M      | 100%       | Maximum variety
```

### Connection Opportunities

**Text ↔ Image**: 250K + 50K = 300K tokens
**Text ↔ Audio**: 250K + 50K = 300K tokens
**Image ↔ Audio**: 50K + 50K = 100K tokens
**All three together**: 50K tokens

Model can find connections via:
- **Direct**: Image+Audio+Text in same sample
- **Transitive**: Image→Text and Text→Audio implies Image↔Audio
- **Multiple pathways**: Redundancy increases convergence likelihood

---

## Detailed Dataset Sources

### 1. Text-Only (400K tokens)

**Purpose**: Semantic richness, abstract concepts, reasoning foundation

**Sources**:
- **Project Gutenberg** (200K tokens):
  - 20 carefully selected books across domains
  - Philosophy: Plato's Republic, Kant's Critique
  - Literature: Shakespeare, Dickens, Melville
  - Science: Darwin's Origin of Species, Newton's Principia

- **The Stack v2** (100K tokens):
  - Quality code samples (Python, C, JavaScript)
  - Well-documented, educational code
  - Algorithms, data structures, design patterns

- **Wikipedia** (100K tokens):
  - College-level articles
  - STEM: Mathematics, physics, CS, biology
  - Humanities: Philosophy, history, linguistics
  - Social sciences: Economics, psychology

**Format**:
```
[TEXT]To be or not to be, that is the question...[/TEXT]
```

### 2. Image + Text (250K tokens)

**Purpose**: Establish visual-semantic primitive connection

**Sources**:

**A. COCO Dataset (150K tokens)**:
- 25,000 images + captions
- Everyday objects, scenes, actions
- Rich descriptions (5 captions per image)

**B. ImageNet Object Labels (50K tokens)**:
- 10,000 object images
- Simple single-word labels: "dog", "cat", "car"
- Clean visual primitives

**C. Abstract Visual Concepts (50K tokens)**:
- **WikiArt** (5,000 paintings):
  - Artist statements
  - Symbolism descriptions
  - Visual metaphor explanations
- **Scientific diagrams**:
  - Chemistry molecules
  - Physics force diagrams
  - Biology anatomy
- **Infographics**:
  - Data visualizations + explanations

**Format**:
```
[IMAGE]
555666777888999
556677888999999
567788899999998
...
[/IMAGE]
[TEXT]A brown dog sitting on grass[/TEXT]
```

### 3. Audio + Text (250K tokens)

**Purpose**: Establish phonetic-semantic primitive connection

**Sources**:

**A. LibriSpeech (150K tokens)**:
- 100 hours of audiobook readings
- Public domain texts + audio
- Natural phonetic variation (multiple speakers)

**B. Complete Audiobook (50K tokens)**:
- **"Moby Dick"** read by professional narrator
- Full text + aligned audio
- Rich vocabulary, narrative structure

**C. Spoken Wikipedia (50K tokens)**:
- College-level articles read aloud
- Technical terminology + audio
- Diverse domains (STEM, humanities)

**Format**:
```
[TEXT]Call me Ishmael. Some years ago...[/TEXT]
[AUDIO]334566788999887766554433221100011223344556677889...[/AUDIO]
```

**Audio Encoding**:
- Compute mel-spectrogram (128 bins, 200ms windows)
- Quantize amplitudes 0-9
- Represent as ASCII text grid

### 4. Audio + Image (50K tokens)

**Purpose**: Cross-modal binding without text mediation

**Sources**:

**A. ESC-50 Environmental Sounds + Images (40K tokens)**:
- 500 sound clips + matching images
- Examples:
  - Dog bark → dog image
  - Car engine → car image
  - Ocean waves → beach image
  - Bird chirp → bird image
  - Footsteps → walking person image

**B. Musical Instruments (10K tokens)**:
- Instrument sound → instrument image
- Piano note → piano image
- Guitar strum → guitar image

**Format**:
```
[IMAGE]
555666777888999
556677888999999
...
[/IMAGE]
[AUDIO]334566788999887766554433221100...[/AUDIO]
```

### 5. Image + Audio + Text (50K tokens)

**Purpose**: Direct triple alignment validation

**Sources**:

**A. Flickr8k Audio Caption Corpus (40K tokens)**:
- 8,000 images
- Each with 5 spoken captions + transcripts
- Perfect natural alignment

**B. Custom Common Objects Dataset (10K tokens)**:
- 100 high-frequency nouns
- Each with:
  - ImageNet image
  - Text label: "dog"
  - TTS audio: spoken word "dog"

**Format**:
```
[IMAGE]
555666777888999
556677888999999
...
[/IMAGE]
[TEXT]dog[/TEXT]
[AUDIO]334566788999887766554433...[/AUDIO]
```

---

## Training Configuration

### Architecture (16×1024 BDH)

```python
BDHConfig(
    vocab_size=256,      # UTF-8 byte-level
    n_embd=1024,         # Neuron count per layer
    n_layer=16,          # Depth for cross-modal binding
    n_head=8,            # Attention heads
    block_size=512,      # Sequence length (longer for audio/image)
)

Total parameters: ~71M
```

**Key features**:
- Shared encoder/decoder weights across all layers
- ReLU-activated sparse representations
- Layer normalization
- Dropout for regularization

### Multi-GPU Training

```python
training_config = {
    'world_size': 2,              # 2× RTX A6000
    'batch_size_per_gpu': 64,     # 128 global batch
    'num_workers': 24,            # Threadripper cores
    'use_amp': True,              # BF16 mixed precision
    'learning_rate': 1e-4,        # Conservative start
    'gradient_clip': 1.0,         # Stability
}
```

**Expected training time**: 2-4 hours to convergence (1M tokens, 16×1024)

### Convergence-Based Training (NOT Fixed Iterations!)

**Stop conditions** (checked every 1000 iterations):

```python
CONVERGENCE_CRITERIA = {
    # Cross-modal alignment (cosine similarity)
    'L2_text_image': > 0.50,
    'L2_text_audio': > 0.50,
    'L2_image_audio': > 0.40,
    'L3_text_image': > 0.70,
    'L3_text_audio': > 0.70,
    'L3_image_audio': > 0.60,

    # Primitive convergence (% difference)
    'L2_text_vs_image': < 20%,
    'L2_text_vs_audio': < 20%,
    'L3_all_modalities': < 15%,

    # Loss plateau
    'train_loss_change': < 0.01 over 500 iterations,
}
```

**Training loop**:
1. Train for 1000 iterations
2. Run convergence analysis:
   - Measure cross-modal alignment per layer
   - Count primitives per modality per layer
   - Check loss plateau
3. If **all criteria met** → STOP (success!)
4. If **no progress after 20k iterations** → STOP (failure, analyze why)
5. Otherwise → continue training

---

## Analysis Pipeline

### Every 1000 Iterations

**1. Cross-Modal Alignment Analysis**

```python
def measure_cross_modal_alignment(model, samples, layer):
    """Measure cosine similarity between modality activations"""

    text_acts = []
    audio_acts = []
    image_acts = []

    # Sample 100 matched concepts (e.g., "dog" in all modalities)
    for concept in matched_concepts:
        text_acts.append(model.get_activations(concept.text, layer=layer))
        audio_acts.append(model.get_activations(concept.audio, layer=layer))
        image_acts.append(model.get_activations(concept.image, layer=layer))

    # Compute pairwise similarities
    text_image_sim = cosine_similarity(text_acts, image_acts).mean()
    text_audio_sim = cosine_similarity(text_acts, audio_acts).mean()
    image_audio_sim = cosine_similarity(image_acts, audio_acts).mean()

    return {
        'text_image': text_image_sim,
        'text_audio': text_audio_sim,
        'image_audio': image_audio_sim,
        'mean': (text_image_sim + text_audio_sim + image_audio_sim) / 3
    }
```

**2. Primitive Count Analysis**

```python
def count_primitives_per_modality(model, layer, num_samples=1000):
    """Count primitives separately for each modality"""

    # Sample activations per modality
    text_activations = sample_activations(model, text_samples, layer)
    audio_activations = sample_activations(model, audio_samples, layer)
    image_activations = sample_activations(model, image_samples, layer)

    # PCA per modality
    text_pca = PCA(n_components=0.95).fit(text_activations)
    audio_pca = PCA(n_components=0.95).fit(audio_activations)
    image_pca = PCA(n_components=0.95).fit(image_activations)

    return {
        'text_primitives': text_pca.n_components_,
        'audio_primitives': audio_pca.n_components_,
        'image_primitives': image_pca.n_components_,
        'convergence': compute_convergence_metric(...)
    }
```

**3. Convergence Visualization**

Real-time dashboard showing:
- Cross-modal alignment curves (L0-L15)
- Primitive counts per modality per layer
- Loss curves
- Convergence criteria status

---

## Expected Results (Hypothesis Validation)

### Success Case: Convergence at L2-L3

```
Layer-by-layer analysis:

L0: Modality-specific primitives
    Text: 45 (characters, bytes)
    Audio: 40 (phonemes, frequency bins)
    Image: 50 (edges, colors)
    Alignment: 0.12 (mostly independent)

L1: Low-level patterns
    Text: 90 (morphemes, bigrams)
    Audio: 85 (syllables, transitions)
    Image: 95 (shapes, textures)
    Alignment: 0.25 (starting to overlap)

L2: Mid-level features (CONVERGENCE STARTS!)
    Text: 125
    Audio: 120
    Image: 130
    Alignment: 0.55 (significant overlap)
    Difference: <8% (converging!)

L3: Shared concepts (CONVERGENCE ACHIEVED!)
    Text: 165
    Audio: 162
    Image: 168
    Alignment: 0.75 (strong alignment)
    Difference: <4% (CONVERGED!)

L4+: Unified semantics
    All modalities: ~200-250 primitives
    Alignment: 0.85+ (fully unified)
```

**Conclusion**: Hypothesis validated! Convergence at L2-L3 with 1M tokens.

**Next steps**:
1. Scale to 10M tokens
2. Measure upper layer behavior (L4-L15)
3. Test zero-shot benchmarks

### Failure Case: No Convergence

```
Layer-by-layer analysis:

L0-L5: Modalities remain divergent
    Text: 45 → 200
    Audio: 40 → 150
    Image: 50 → 180
    Alignment: 0.15 → 0.35 (insufficient)
    Difference: >30% at all layers

Conclusion: 1M tokens insufficient for convergence
```

**Possible causes**:
1. **Insufficient aligned data**: Need more Image+Audio+Text samples
2. **Wrong encoding**: Audio/image representation not compatible
3. **Architecture limitation**: 16 layers not enough for cross-modal binding
4. **Data distribution**: Need higher quality aligned samples

**Next steps**:
1. Try 10M tokens (scale up)
2. Increase triple-aligned samples (Image+Audio+Text)
3. Try different encoding strategies
4. Analyze failure modes in detail

### Partial Success: Convergence at L4-L5

```
L0-L2: Modalities divergent
L3: Starting to converge (~25% difference)
L4: Strong convergence (~10% difference)
L5: Fully converged (<5% difference)

Conclusion: Convergence possible but requires more abstraction layers
```

**Interpretation**: Initial hypothesis wrong, but architecture works!

**Next steps**:
1. Validate with more data (10M tokens)
2. Consider 20-layer architecture for future experiments
3. Analyze what happened at L4-L5

---

## Implementation Roadmap

### Week 1: Data Collection

**Days 1-2: Text-only (400K tokens)**
- [ ] Download 20 Gutenberg books
- [ ] Sample The Stack v2 quality code
- [ ] Download Wikipedia articles
- [ ] Process, deduplicate, validate

**Days 3-4: Image+Text (250K tokens)**
- [ ] Download COCO train2017 (25k images)
- [ ] Download ImageNet samples (10k images)
- [ ] Download WikiArt paintings (5k images)
- [ ] Process images → 28×28 grayscale grids
- [ ] Encode as text strings

**Days 5-6: Audio+Text (250K tokens)**
- [ ] Download LibriSpeech train-clean-100
- [ ] Find 1 complete audiobook + text
- [ ] Download Spoken Wikipedia samples
- [ ] Process audio → spectrograms → text grids

**Day 7: Audio+Image (50K tokens)**
- [ ] Download ESC-50 dataset
- [ ] Find matching images for each sound
- [ ] Process and align

**Day 8: Image+Audio+Text (50K tokens)**
- [ ] Download Flickr8k Audio Captions
- [ ] Create custom common objects dataset (TTS)
- [ ] Process and align all three modalities

**Day 9: Integration & Validation**
- [ ] Combine all datasets
- [ ] Verify token counts (1M total)
- [ ] Validate modality distribution (40/25/25/5/5)
- [ ] Test dataloader on sample batch

### Week 2: Training & Analysis

**Day 10: Launch Training**
- [ ] Configure 16×1024 BDH
- [ ] Set up multi-GPU (2× A6000)
- [ ] Launch convergence-based training
- [ ] Monitor initial iterations

**Days 11-12: Monitor Convergence**
- [ ] Run analysis every 1000 iterations
- [ ] Plot cross-modal alignment curves
- [ ] Track primitive convergence
- [ ] Check for early stopping conditions

**Day 13-14: Final Analysis**
- [ ] Analyze final checkpoint
- [ ] Validate hypothesis (L2-L3 convergence?)
- [ ] Measure cross-modal alignment
- [ ] Generate visualizations
- [ ] Document findings

**Total timeline**: ~14 days (2 weeks)

---

## Success Criteria

### Minimum Viable (MVP)

1. ✅ Training completes without errors
2. ✅ All modality combinations present in batches
3. ✅ Cross-modal alignment >0.50 at some layer
4. ✅ Modalities show some primitive convergence (<30% difference)

### Target Goals

1. ✅ Cross-modal alignment >0.70 at L2-L3 (validates hypothesis)
2. ✅ Primitive convergence <15% difference at L3
3. ✅ Model generalizes to unseen concepts
4. ✅ Clear convergence layer identified

### Stretch Goals

1. ✅ Cross-modal generation works:
   - Text "dog" → generates dog image
   - Dog bark audio → generates "dog" text
   - Dog image → generates /dɔg/ audio
2. ✅ Transitive reasoning:
   - Image+Text trained, Audio+Text trained
   - Model infers Image↔Audio without direct training
3. ✅ Convergence with <1M tokens (efficiency validated)

---

## Risk Assessment

### Low Risk
- ✅ Data availability (all sources identified and accessible)
- ✅ Training infrastructure (proven on 6×256 baseline)
- ✅ Analysis scripts (already validated)

### Medium Risk
- ⚠️ Convergence may require >1M tokens
- ⚠️ Audio/image encoding may need tuning
- ⚠️ Alignment metrics may need adjustment

### High Risk (Mitigations)
- ❌ **No convergence at all**
  - Mitigation: Try 10M tokens, richer aligned data
- ❌ **Convergence at wrong layer (L8+)**
  - Mitigation: Increase aligned samples, analyze pathways
- ❌ **Data processing bottlenecks**
  - Mitigation: Parallelize, use 24 CPU cores

---

## Key Research Questions

### Primary Questions (This Experiment)

1. **Where do modalities converge?**
   - Hypothesis: L2-L3
   - Alternatives: L0-L1, L4-L5, L8+, or no convergence

2. **How much aligned data is needed?**
   - Testing: 1M tokens
   - If insufficient: Try 10M, 100M

3. **Can transitive reasoning work?**
   - Train: Image+Text, Audio+Text (separately)
   - Test: Does Image↔Audio emerge?

### Secondary Questions (Future Work)

4. **Does architecture depth matter?**
   - Compare: 12×1024 vs 16×1024 vs 20×1024

5. **What's the minimal alignment ratio?**
   - Can we get convergence with 1% triple-aligned?
   - Or do we need 10%? 20%?

6. **How does encoding affect convergence?**
   - Test: Different audio/image representations

---

## Post-Experiment Plan

### If Success (Convergence Validated)

**Immediate**:
1. Document convergence layer (L2-L3 or other)
2. Publish findings (internal documentation)
3. Use extra data for fine-tuning experiments

**Next Phase**:
1. Scale to 10M tokens
2. Measure upper layer behavior (L4-L15)
3. Test on zero-shot benchmarks (LSAT, HellaSwag, MMLU)
4. Validate diffusion capabilities (image generation)

### If Failure (No Convergence)

**Analysis**:
1. Measure alignment at all layers (where did it fail?)
2. Analyze modality-specific primitives (are they compatible?)
3. Check encoding quality (are spectrograms/grids meaningful?)
4. Review data distribution (need more aligned samples?)

**Next Attempt**:
1. Scale to 10M tokens
2. Increase triple-aligned ratio (5% → 20%)
3. Try different encoding strategies
4. Consider architectural changes

---

## Files & Artifacts

### Code Files to Create

```
experiments/phase1_text_enrichment/code/
├── data_collection/
│   ├── download_text.py              # Gutenberg, Stack, Wikipedia
│   ├── download_images.py            # COCO, ImageNet, WikiArt
│   ├── download_audio.py             # LibriSpeech, audiobooks
│   ├── create_aligned_datasets.py    # Combine modalities
│   └── validate_dataset.py           # Check token counts, distribution
│
├── preprocessing/
│   ├── audio_to_grid.py              # Spectrogram → text encoding
│   ├── image_to_grid.py              # Image → text encoding
│   └── alignment_utils.py            # Match text+audio, text+image
│
├── training/
│   ├── multimodal_dataloader.py      # Load all modality combinations
│   ├── train_to_convergence.py       # Convergence-based training loop
│   └── convergence_criteria.py       # Check alignment, primitive counts
│
└── analysis/
    ├── measure_alignment.py          # Cross-modal cosine similarity
    ├── count_primitives.py           # PCA per modality per layer
    ├── visualize_convergence.py      # Dashboard, plots
    └── generate_report.py            # Automatic summary document
```

### Analysis Outputs

```
experiments/phase1_text_enrichment/runs/multimodal_1M/
├── checkpoints/
│   ├── checkpoint_iter_1000.pt
│   ├── checkpoint_iter_2000.pt
│   ├── ...
│   └── checkpoint_converged.pt       # Final (when criteria met)
│
├── analysis/
│   ├── alignment_per_layer.json      # Cross-modal similarities
│   ├── primitives_per_layer.json     # Counts per modality
│   ├── convergence_timeline.json     # When did it converge?
│   └── training_curves.png
│
└── EXPERIMENT_REPORT.md              # Auto-generated summary
```

---

## Summary

**Experiment**: Test where text, audio, image modalities converge in BDH architecture

**Method**: Train 16×1024 BDH on 1M tokens with maximum variety of modality combinations

**Hypothesis**: Convergence at L2-L3

**Success**: Cross-modal alignment >0.70 and primitive convergence <15% at L2-L3

**Timeline**: 2 weeks (1 week data, 1 week training+analysis)

**Impact**: Validates multimodal learning capability and informs scaling strategy

---

**Status**: Design complete, ready to begin data collection
**Next Step**: Download and process text-only corpus (400K tokens)
**Expected Completion**: November 15, 2025

