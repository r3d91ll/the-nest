# Multimodal Grokking Experiment - Complete Setup

## Date: 2025-11-02
## Status: Ready to Launch

---

## Dataset Summary

### ✅ **239,205 Total Multimodal Samples**

**Location:** `/home/todd/olympus/models/BDH/training-datasets/`

| Modality | Source | Samples | File |
|----------|--------|---------|------|
| Text | Arithmetic | 25,000 | `arithmetic/level*.jsonl` |
| Text | Python Code | 20,000 | `python_examples/level*.jsonl` |
| Audio | ESC-50 (spectrograms) | 500 | `audio/esc50_spectrograms.jsonl` |
| Audio | LibriSpeech (transcripts) | 28,539 | `audio/librispeech_transcripts.jsonl` |
| Audio | **Phonetics (CMUDict)** | 135,166 | `audio/phonetic_pronunciations.jsonl` ← **NEW!** |
| Image | COCO (captions) | 30,000 | `image/coco_captions.jsonl` |

**Key Features:**
- ✅ NO curriculum levels (uniform sampling)
- ✅ True cross-modal data (text ↔ audio ↔ image)
- ✅ **Phonetic bridge** (text → ARPABET → audio) for pronunciation learning
- ✅ Foundation for multilingual learning

---

## New Dataloader

**File:** `experiments/phase2_grokking_study/code/unified_multimodal_dataloader.py`

**Key Changes:**
- Simple uniform sampling (no curriculum complexity)
- Each batch: 1/10 probability from each source
- Returns `(x, y, modality)` for cross-modal tracking

**Usage:**
```python
from unified_multimodal_dataloader import UnifiedMultimodalDataLoader

dataloader = UnifiedMultimodalDataLoader(
    datasets_root=Path("training-datasets"),
    batch_size=1,
    block_size=256,
    device='cuda:0',  # or cuda:1
    split='train'
)

x, y, modality = dataloader.get_batch()
# modality is 'text', 'audio', or 'image'
```

---

## Experiments

### **Experiment A: Phase 1 - Convergence Only (GPU 0)**

**Goal:** Train to convergence, then stop
**Duration:** 1-2 days
**Port:** 8052
**Stopping Criteria:**
- Validation loss plateau (<1% change over 500 iterations)
- OR validation loss ≤ 95% of estimated asymptote
- OR max 50,000 iterations

**Files:**
- Training: `experiments/phase1_unified_convergence/code/train_convergence.py`
- Launch: `experiments/phase1_unified_convergence/launch_with_dashboard.sh`

**Status:** ✅ Updated with new unified multimodal dataloader

---

### **Experiment B: Phase 2 - Grokking (GPU 1)**

**Goal:** Train until grokking detected
**Duration:** 7-10 days (estimated)
**Port:** 8050
**Stopping Criteria:** ≥3/5 grokking criteria met:
1. Gap Collapse (val-train < 0.05)
2. Plateau → Drop (>30% sudden reduction)
3. Sustained Improvement (negative slope, R²>0.5)
4. **Cross-Modal Transfer** (all modalities improving) ← **NOW REAL!**
5. Statistical Stability (CV < 0.02)

**Files:**
- Training: `experiments/phase2_grokking_study/code/train_grokking.py`
- Launch: `experiments/phase2_grokking_study/launch_with_dashboard.sh`

**Status:** ✅ Updated with new dataloader & real cross-modal metrics

---

## Real Cross-Modal Metrics

**Implementation:** Measures loss separately for each modality

```python
def compute_cross_modal_metrics(model, dataloader, max_samples_per_modality=20):
    """
    Returns: {'text': loss, 'audio': loss, 'image': loss}

    Grokking detected when ALL modalities improve together
    (not just memorizing each separately)
    """
```

**Detection Logic:**
- Early training: Text improves, but audio/image stuck (no transfer)
- **Grokking**: All modalities improve simultaneously (transfer working!)

---

## 🎯 Retrospective Grokking Analysis

**Critical Feature:** Individual criterion tracking for "near-grokking" states

**Problem:** Grokking might happen with different criteria aligning at different times:
- Iteration 1000: Gap Collapse + Plateau Drop ✓✓
- Iteration 1050: Gap Collapse + Cross-Modal Transfer ✓✓
- Never catch all 3+ together in same check!

**Solution:** Every evaluation (every 10 iterations) logs ALL 5 criteria individually:
```json
{
  "iteration": 1000,
  "grokking_score": 2,
  "grok_gap_collapse": true,
  "grok_plateau_drop": true,
  "grok_sustained_improvement": false,
  "grok_cross_modal_transfer": false,
  "grok_statistical_stability": false
}
```

**Near-Grokking Checkpoints:**
- When 2+ criteria met: Saves `near_grokking_iter_1000_score_2.pt`
- Console alert: `⚠️ NEAR-GROKKING: 2/5 criteria met: gap_collapse, plateau_drop`
- Allows restarting from promising states if full grokking is missed

**Retrospective Analysis Workflow:**
1. Training runs for days, never hits 3/5 threshold
2. Grep metrics.jsonl for "near-grokking" states
3. Find iteration where 2 criteria were stable
4. Restart from that checkpoint, run longer with different hyperparams

**Dashboard Display:**
- Live dashboard shows **Criterion Hit Counts (Lifetime)**
- Big numbers showing how many times each criterion was met
- Example: "Gap Collapse: 47" means it was met 47 times across all checks
- Green numbers = criterion has hit, Gray = never hit
- Helps identify which criteria are "close" vs "far" from alignment

---

## ✅ READY TO LAUNCH!

**Both training scripts have been updated and are ready to run.**

### Launch Both Experiments

```bash
# Terminal 1: Phase 2 Grokking (GPU 1, Port 8050)
cd /home/todd/olympus/models/BDH/experiments/phase2_grokking_study
./launch_with_dashboard.sh

# Terminal 2: Phase 1 Convergence (GPU 0, Port 8052)
cd /home/todd/olympus/models/BDH/experiments/phase1_unified_convergence
./launch_with_dashboard.sh
```

---

## Expected Results

**After 1-2 days (Phase 1 converges):**
- Run baseline benchmarks on Phase 1 converged model
- Begin reward-based adaptation testing
- Phase 2 still training toward grokking

**After 7-10 days (Phase 2 grokking detected):**
- Run same benchmarks on Phase 2 grokked model
- Compare:
  - Baseline accuracy (convergence vs grokking)
  - Reward learning rate
  - Cross-modal generalization
  - ROI: Was extended grokking training worth 5-8 extra days?

---

## Why This Experiment Matters

**Research Question:** Does curriculum cycling + extended training induce grokking that leads to better generalization than simple convergence?

**Novel Aspects:**
1. **True multimodal grokking** (not just text)
2. **Phonetic bridge** (enables pronunciation + multilingual learning)
3. **Controlled A/B test** (same data, same architecture, only stopping criterion differs)
4. **ROI analysis** (convergence + rewards vs extended grokking)

**Publishable if successful!**

---

## Files Created Today

- `training-datasets/audio/esc50_spectrograms.jsonl` (500 samples)
- `training-datasets/audio/librispeech_transcripts.jsonl` (28,539 samples)
- `training-datasets/audio/phonetic_pronunciations.jsonl` (135,166 samples) ← **Critical for pronunciation**
- `training-datasets/image/coco_captions.jsonl` (30,000 samples, balanced from 591K)
- `experiments/phase2_grokking_study/code/unified_multimodal_dataloader.py` ← **New dataloader**
- `/tmp/cross_modal_metrics.py` ← **Real cross-modal implementation**

---

## Key Insight from Today

**Original mistake:** Used "curriculum levels" as training order, created moving target that prevented grokking.

**Fix:** Curriculum levels were for ensuring foundational primitives are included, NOT for ordering. Uniform sampling lets the model discover the structure naturally - which is exactly what enables grokking!

**The phonetics addition:** Creates universal bridge between text and audio, critical for:
- Proper pronunciation
- Accent modeling
- Multilingual transfer (phonemes are universal)
- Text-to-speech and speech-to-text learning

This is now a **complete multimodal grokking experiment** ready to run!
