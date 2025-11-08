# 85-Primitive Experiments - Setup Status

**Date**: 2025-11-08
**Status**: In Progress - Ready to build curriculum

---

## Experiments Configured

### 1. BDH_Paper_85-Control (Unconstrained)

**Location**: `/home/todd/olympus/models/BDH/experiments/BDH_Paper_85-Control/`

**Purpose**: Baseline with tight curriculum, no Layer 0 constraint

**Configuration**:
- Primitives: 85 core English
- Layer 0: Unconstrained (natural ReLU)
- Device: cuda:0
- Iterations: 20,000

**Status**: ✅ README created, directories ready

---

### 2. BDH_Paper_85-L0 (Constrained)

**Location**: `/home/todd/olympus/models/BDH/experiments/BDH_Paper_85-L0/`

**Purpose**: Treatment with Layer 0 top-k=85 constraint

**Configuration**:
- Primitives: 85 core English
- Layer 0: top-k=85 constraint
- Device: cuda:1
- Iterations: 20,000

**Status**: ✅ README created, directories ready

---

## What's Done

1. ✅ **Experiment directories created**
   - BDH_Paper_85-Control/
   - BDH_Paper_85-L0/

2. ✅ **README files written**
   - Complete experimental design
   - Hypothesis statements
   - Success criteria
   - Expected outcomes

3. ✅ **Directory structure**
   - code/ (for training scripts)
   - data_85primitives_tight/ (for curriculum - to be populated)
   - runs/ (for outputs)

4. ✅ **Previous experiments marked complete**
   - BDH_Paper_256-L0: COMPLETED notes added
   - BDH_Paper_500M: COMPLETED notes added
   - 45K iteration analysis documented

---

## What's Pending

### Critical Path (Must Do Before Launch)

1. **Build 85-primitive tight curriculum** (Phase 0-7)
   - Phase 0: Primitives + syllables (1,000 iterations)
   - Phase 1: Add 1,000 words (2,000 iterations)
   - Phase 2: Add 1,000 words (2,000 iterations)
   - Phase 3-5: Dictionary words + sentences (4,500 iterations)
   - Phase 6: Paragraphs (4,000 iterations)
   - Phase 7: Long-form text (6,500 iterations)
   - **Total**: ~475 MB

2. **Copy/adapt training scripts**
   - Control: Copy from BDH_Paper_500M, remove top-k
   - Treatment: Copy from BDH_Paper_256-L0, update layer0_topk=85

3. **Create dataset loader**
   - Multi-phase dataset (8 phases: 0-7)
   - Phase transition logic
   - Copy from existing experiments

4. **Test launch**
   - Verify both experiments start without errors
   - Check first 10-100 iterations
   - Confirm metrics logging

---

## Curriculum Building Strategy

### Approach 1: Quick Prototype (Recommended for now)

**Goal**: Get experiments running ASAP to validate approach

**Steps**:
1. Build **Phase 0 only** (primitives + syllables, 1,000 iterations)
2. Copy training scripts with Phase 0 data only
3. Launch 1,000-iteration test runs
4. Verify Layer 0 utilization reaches 95-100%
5. **If successful**: Build remaining phases (1-7)
6. **If issues**: Debug before committing to full curriculum

**Time estimate**: 2-3 hours for Phase 0 + test launch

---

### Approach 2: Full Build (Complete but slower)

**Goal**: Build all 7 phases before any testing

**Steps**:
1. Download word lists (Oxford 1000, 2000, 5000, Webster's)
2. Build syllable database
3. Write all phase builders (Phase 0-7)
4. Generate all curriculum data (~475 MB)
5. Copy training scripts
6. Launch full experiments

**Time estimate**: 6-8 hours for full curriculum build

---

## Recommended Next Steps

**Option A: Quick Validation (Recommended)**

1. Build Phase 0 curriculum only (~1 hour)
2. Copy training scripts, set max_iters=1000 (~30 min)
3. Launch test runs (~30 min of training)
4. Check Layer 0 utilization at iteration 1000
5. If 95-100%: Build remaining phases
6. If <95%: Debug and adjust

**Advantages**:
- Fast validation of core hypothesis
- Can catch issues early
- Less wasted effort if design needs tweaking

---

**Option B: Full Build Then Launch**

1. Build complete curriculum Phase 0-7 (~6 hours)
2. Copy all training scripts (~1 hour)
3. Launch full 20K iteration runs (~10 hours)

**Advantages**:
- Complete results in one run
- No interruptions

---

## Current Status Summary

**Completed**:
- ✅ Experiment design finalized
- ✅ Directories created
- ✅ READMEs written
- ✅ Previous experiments archived
- ✅ 85 primitives defined
- ✅ Tight curriculum design documented

**Next Task**: Build curriculum (Phase 0 minimum, or Phase 0-7 full)

**Estimated Time to Launch**:
- Quick validation: 2-3 hours
- Full build: 7-9 hours

---

## References

- **Tight Curriculum Design**: `/home/todd/olympus/models/BDH/TIGHT_CURRICULUM_DESIGN.md`
- **85 Primitives**: `/home/todd/olympus/models/BDH/CORE_85_PRIMITIVES.txt`
- **Next Experiment Proposal**: `/home/todd/olympus/models/BDH/NEXT_EXPERIMENT_PROPOSAL.md`
- **45K Analysis**: `/home/todd/olympus/models/BDH/experiments/45K_ITERATION_ANALYSIS.md`

---

**Decision Point**: User chooses Quick Validation (Option A) or Full Build (Option B)

**Last Updated**: 2025-11-08 08:50
