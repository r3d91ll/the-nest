# Experiment Notes: BDH_Philosophy_Conversational_POC

**Date**: 2025-11-08
**Experiment ID**: BDH_Philosophy_Conversational_POC
**Status**: Setup Phase
**Role**: Proof of Concept - Testing conversational philosophy curriculum

---

## Implementation Log

### 2025-11-08 Evening - Experiment Design

**Motivation**:
- All previous pedagogical experiments (BDH_Paper_256-L0, BDH_Paper_85-Control, BDH_Paper_85-L0) plateaued early with poor inference quality
- User insight: Pedagogy works for humans with sensory grounding, not for pure language models
- Hypothesis: Natural conversational data about philosophy will drive iteration-depth specialization through Hebbian self-organization

**Key Architectural Understanding**:
- Created `TRANSFORMER_VS_BDH.md` to document critical differences
- BDH uses shared encoder/decoder across ALL iterations (not separate layer parameters)
- block_size is training batch parameter, NOT context window limit
- BDH's recurrent Hebbian state maintains unlimited sequence context

**Configuration Decisions**:
- block_size=256: Optimized for speed (~5 hours vs ~19 hours for 1024)
- n_layer=12: 12 iterations through shared transformation
- No architectural constraints: Test natural emergence
- 15M characters: Enough for POC without excessive time investment

**Dataset Strategy**:
- 25% classical texts (Plato, Aristotle, Euclid, Descartes)
- 75% Computer Science Stack Exchange (quality-filtered)
- Interleave classical reasoning with CS discussions for cross-context Hebbian strengthening
- Pattern: 1 classical chunk → 3 CS chunks (emphasizes conversational CS content)

---

## Dataset Construction Progress

### Sources Identified

**Classical Texts** (Project Gutenberg):
- Plato: Republic (Book I), Euthyphro, Apology
- Aristotle: Nicomachean Ethics
- Descartes: Meditations on First Philosophy
- Euclid: Elements (Book I - geometry proofs)

**Stack Exchange** (Hugging Face datasets):
- `habedi/stack-exchange-dataset` (cs.csv - Computer Science SE)
- Topics: Algorithms, data structures, computational theory, systems

### Quality Filters Applied

**Computer Science Stack Exchange**:
```python
def filter_cs_se_quality(thread):
    return (
        len(thread.get('title', '')) >= 20 and  # Substantive titles
        len(thread.get('body', '')) >= 100       # Detailed questions
    )
```

### Interleaving Strategy

**Pattern**:
```
Classical text chunk (500-800 chars)
↓
CS discussion 1 (300-500 chars)
↓
CS discussion 2 (300-500 chars)
↓
CS discussion 3 (300-500 chars)
↓
Next classical text chunk
```

**Example**:
```
[Plato Euthyphro: "What is piety?" - 650 chars]
[CS SE: "Algorithm correctness proof strategy" - 400 chars]
[CS SE: "Time complexity analysis methodology" - 380 chars]
[CS SE: "Data structure invariants" - 420 chars]
[Aristotle Ethics: "Definition of virtue" - 580 chars]
```

**Why this works**: Hebbian learning strengthens when neurons co-activate across contexts. Seeing abstract reasoning in philosophy → activates neurons. Seeing abstract reasoning in CS → activates SAME neurons → connection strengthens. 75/25 ratio emphasizes conversational CS content while grounding in classical reasoning patterns.

---

## Training Script Design

### Metrics to Collect

**Per-iteration depth** (critical for BDH):
- activation_mean for iterations [0, 3, 6, 9, 11]
- activation_max for iterations [0, 3, 6, 9, 11]

**Hebbian state**:
- hebbian_state_norm (overall attention strength)
- hebbian_state_sparsity
- hebbian_learning_pct

**Standard training**:
- loss, accuracy, perplexity, gradient_norm
- GPU utilization and memory

**Collected every 100 iterations** to track progression

### Checkpoint Strategy

- Save checkpoint every 5000 iterations
- Keep last 3 checkpoints
- Save final checkpoint at iteration 58593

### Early Stopping

**NOT used** - we want to see full training dynamics even if loss plateaus

---

## Expected Milestones

### Iteration 1000 (~5 minutes)
**Check**: Training running stably, loss decreasing from initial ~6.0

### Iteration 5000 (~25 minutes)
**Check**:
- Loss below 2.0
- Some iteration-depth differentiation starting to appear
- Hebbian state norm increasing

### Iteration 15000 (~1.5 hours)
**Critical checkpoint**:
- Compare to BDH_Paper_85-L0 which plateaued at 15-20K
- Loss should still be decreasing
- Iteration-depth specialization should be visible

### Iteration 30000 (~3 hours)
**Check**:
- Stable iteration patterns emerged
- Hebbian strengthening measurable
- Loss continuing to decrease (no plateau)

### Iteration 58593 (~5 hours, completion)
**Full evaluation**:
- Iteration-depth specialization analysis
- Hebbian state analysis
- Generation quality testing
- Comparison to pedagogical baselines

---

## Evaluation Plan

### Quantitative Analysis

1. **Iteration-Depth Specialization**:
   - Plot activation magnitude by iteration depth
   - Compare philosophical text vs simple text activation profiles
   - Statistical test: Do mid-iterations (6-8) activate more for philosophy?

2. **Hebbian Strengthening**:
   - Track attention state matrix norm over training
   - Identify which iteration depths show strongest strengthening
   - Check if concept-word pairs have high co-activation

3. **Loss Trajectory**:
   - Does it plateau at 15-20K like pedagogical experiments?
   - Or continue decreasing through 58K iterations?

4. **Perplexity on Held-Out**:
   - Test on held-out Stack Exchange threads
   - Compare to random baseline and pedagogical experiments

### Qualitative Analysis

1. **Generation Quality**:
   - Complete philosophical sentences: "Justice is..."
   - Complete Socratic questions: "What is..."
   - Check coherence and concept consistency

2. **Concept Usage**:
   - Does it use "justice" appropriately?
   - Can it complete arguments logically?
   - Does it show understanding vs pattern matching?

### Comparison to Baselines

**BDH_Paper_85-L0** (tight pedagogy):
- Plateaued at iter 20K, loss 0.23, acc 91%
- Poor inference quality (rote memorization)

**BDH_Philosophy_Conversational_POC** (this experiment):
- Expect: No plateau, continuing improvement
- Expect: Better inference (learned concepts, not just patterns)

---

## Risk Mitigation

### Risk: Dataset too small (15M chars)
**Mitigation**: This is POC, if successful we scale to 50M chars

### Risk: Interleaving ratio wrong
**Mitigation**: Can adjust in next iteration based on results

### Risk: Still plateaus like pedagogy
**Mitigation**: Diagnose WHY (dataset composition? Architecture? Training params?)

### Risk: No iteration-depth specialization
**Mitigation**: May need more iterations, or different metrics to detect it

---

## Success Decision Tree

```
After 58K iterations:

Loss still decreasing?
├─ YES → Good sign
│  └─ Iteration-depth specialization visible?
│     ├─ YES → Strong success, scale to 50M chars
│     └─ NO → Partial success, investigate metrics
│
└─ NO (plateaued) →
   └─ Plateaued before 20K?
      ├─ YES → Similar to pedagogy, dataset may still be too simple
      └─ NO → Better than pedagogy, may just need more diverse data
```

---

## Next Steps After POC

### If Strong Success
1. Scale dataset to 50M characters
2. Train to 200K iterations
3. Add more diverse sources (more philosophers, more SE categories)
4. Test with larger block_size to see if it improves

### If Partial Success
1. Analyze which metric failed
2. Adjust dataset composition
3. Try different interleaving strategies
4. May need longer training

### If Failure
1. Deep dive into what went wrong
2. Check if data is actually different enough from pedagogy
3. Consider if BDH architecture has fundamental limitations
4. May need multimodal grounding after all

---

## Files Created

- [x] `README.md` - Full experimental design
- [x] `EXPERIMENT_NOTES.md` - This file
- [x] `code/build_dataset.py` - Dataset construction script
- [x] `code/train.py` - Training script
- [x] `launch_training.sh` - Automated launch script (screen session + logging)
- [ ] `data/interleaved_15M.txt` - Final dataset (to be created by build_dataset.py)

---

## GPU Allocation

**Device**: cuda:0 (RTX A6000, 48 GB VRAM)
**Expected VRAM usage**: ~2.4 GB (plenty of headroom)
**Training time**: ~5 hours
**Screen session**: `train_phil_poc`

---

## Launch Command (When Ready)

```bash
cd /home/todd/olympus/models/BDH/experiments/BDH_Philosophy_Conversational_POC
source ../../venv/bin/activate

# Build dataset
python code/build_dataset.py

# Launch training in screen
screen -dmS train_phil_poc bash -c "source ../../venv/bin/activate && cd code && python -u train.py --clean-start > ../training.log 2>&1"

# Monitor
tail -f training.log
screen -r train_phil_poc

# Dashboard (from BDH root)
python -m src.utils.dashboard.app --port 8080
```

---

## Implementation Complete

### 2025-11-08 21:00 - Scripts Ready

**All code implementation complete:**
- ✅ `code/build_dataset.py` - Downloads and interleaves 15M character dataset
- ✅ `code/train.py` - Full training loop with per-iteration metrics
- ✅ `launch_training.sh` - Automated launch in screen session

**Key features implemented:**
- Per-iteration-depth tracking (iterations 0, 3, 6, 9, 11)
- Hebbian state metrics (encoder/decoder norms, sparsity)
- Standard training metrics (loss, accuracy, perplexity, gradient norm)
- Checkpoint every 5000 iterations (keep last 3)
- JSONL metrics logging for dashboard integration
- Clean-start argument support

**Ready to launch:**
```bash
cd /home/todd/olympus/models/BDH/experiments/BDH_Philosophy_Conversational_POC

# Option 1: Build dataset + launch training (automated)
./launch_training.sh

# Option 2: Manual steps
source ../../venv/bin/activate
python code/build_dataset.py    # ~30 min to download/process
python code/train.py --clean-start  # ~5 hours

# Launch dashboard (separate terminal, from BDH root)
cd /home/todd/olympus/models/BDH
python -m src.utils.dashboard.app --port 8080
```

---

**Last Updated**: 2025-11-08 21:00
**Status**: Implementation complete, ready to launch
