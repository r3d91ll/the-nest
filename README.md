# BDH-MemGPT Integration Project

**Original BDH Paper**: [The Dragon Hatchling (arXiv:2509.26507)](https://doi.org/10.48550/arXiv.2509.26507)
**Official Repo**: https://github.com/pathwaycom/bdh
**Our Fork**: https://github.com/r3d91ll/bdh

---

## Project Goal

Combine **BDH's biological Hebbian learning** with **MemGPT's hierarchical memory** to create the first memory-augmented language model with interpretable, brain-inspired dynamics, validated using the **Temporal Conveyance Framework**.

**Novel Contribution**: First integration of biological learning + hierarchical memory + Conveyance validation

---

## Status: Day 1 Complete ✓

### What We Built
- ✅ BDH baseline training complete (1000 iterations, 30 minutes)
- ✅ Instrumentation for Conveyance measurements
- ✅ Biological learning validated: 50% → 22.7% sparsity
- ✅ Hebbian specialization: 3.6-5% (matches paper!)

### Key Results
```
Sparsity Evolution:
  Overall:  50.0% → 22.7%  (-55%)
  Layer 0:  50.0% → 19.4%  (most selective)
  Hebbian:  25.0% → 3.6%   (highly focused!)
  Loss:      5.66 → 1.53   (-73%)
```

### Artifacts
- `results/final_model.pt` (290MB) - Trained model
- `results/final_synapses.npz` (97MB) - Synapse matrices
- `results/checkpoint_{200,400,600,800}/` - Training evolution
- `TRAINING_RESULTS.md` - Complete analysis
- `MEMGPT_BDH_DESIGN.md` - Integration architecture

---

## Quick Start

```bash
# Setup
cd /home/todd/olympus/models/BDH
source venv/bin/activate

# View results
cat results/final_sparsity.json
cat TRAINING_RESULTS.md

# Analyze synapses (Conveyance)
python -c "import numpy as np; s = np.load('results/final_synapses.npz'); print(s.files)"
```

---

## Next Steps

**Day 2**: Conveyance analysis (D_eff, β) + MemGPT integration
**Week 1**: Complete MemGPT-BDH prototype
**Week 2**: Memory experiments (structured vs random)
**Week 3-4**: Paper draft + arXiv submission

See `MEMGPT_BDH_DESIGN.md` for complete plan.

---

**Documentation**:
- `README_ORIGINAL.md` - Original BDH README
- `MEMGPT_BDH_DESIGN.md` - Architecture plan
- `TRAINING_RESULTS.md` - Baseline analysis
- `DAY_1_SUMMARY.md` - Progress report
