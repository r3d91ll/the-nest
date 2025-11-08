# Infrastructure Extraction Summary

**Date**: 2025-11-06
**Source**: `experiments/bdh_1b/`
**Destination**: `src/` (reusable infrastructure)

## What Was Extracted

### 1. BDH Metrics → `src/models/`

**Files**:
- `bdh_metrics.py` - Layer-wise statistics, connection density, primitive counts
- `BDH_METRICS_GUIDE.md` - Usage documentation

**Purpose**: Reusable BDH model instrumentation for any experiment

**Usage**:
```python
from src.models.bdh_metrics import BDHMetrics

metrics = BDHMetrics(model)
stats = metrics.compute_metrics(batch)
```

### 2. Data Generators → `src/training/data_generators/`

**Files** (9 generators):
- `extract_wiktionary_cache.py` - Wiktionary vocabulary extraction (fixed namespace bug)
- `extract_pdf_to_text.py` - PyMuPDF-based PDF extraction
- `generate_phase2_content.py` - Elementary language/math with preambles
- `generate_phase3_language.py` - Advanced vocabulary
- `generate_phase3_math.py` - Algebra, geometry
- `generate_cs_content.py` - **48-worker parallel man page extraction**
- `generate_phase4_5_language.py` - Philosophy + science literature
- `generate_phase4_5_math.py` - Calculus, differential equations
- `generate_vocabulary_iterations.py` - Legacy vocabulary generator

**Purpose**: Model-size agnostic data generation for any BDH experiment

**Key Features**:
- ✅ Multiprocessing optimization (48 workers on Threadripper)
- ✅ LRU caching for man pages (10-15x speedup)
- ✅ Philosophy + science focus (better than pure literature)
- ✅ Real man pages (authentic documentation)
- ✅ Progressive curriculum (5 phases, scalable difficulty)

### 3. Documentation

**Files**:
- `src/training/data_generators/README.md` - Usage guide, performance notes
- `src/training/data_generators/__init__.py` - Package exports, base paths

## What Stayed in Experiment

**Experiment-specific files** (in `experiments/bdh_1b/`):
- `code/train.py` - Training script (1B-specific)
- `README.md` - Experiment documentation
- `EXPERIMENT_STATUS.md` - Pause status, lessons learned
- `runs/` - Experiment outputs (gitignored)

**Generated data** (gitignored but preserved):
- `data/phase*_*/` - 20,834 iteration files already generated
- `data/preambles/` - 1.2KB primitive definitions
- `data/math_facts/` - Arithmetic fact tables

## Why This Matters

### Before Extraction
❌ Infrastructure code locked in experiment directory
❌ Can't reuse generators for other experiments
❌ Need to copy/paste code between experiments

### After Extraction
✅ Reusable infrastructure in `src/`
✅ Works for any model size (25M, 403M, 500M, 1B+)
✅ Single source of truth for data generation
✅ Easy to import: `from src.training.data_generators import ...`

## Usage Examples

### From Any Experiment

```python
# In experiments/my_500m_experiment/code/prepare_data.py
import sys
from pathlib import Path

# Add BDH root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from src.training.data_generators.generate_phase3_math import generate_phase3_math

# Generate math data for 500M experiment
generate_phase3_math(
    output_dir=Path("../data/phase3_math"),
    num_iterations=2500
)
```

### From Command Line

```bash
cd /home/todd/olympus/models/BDH

# Extract Wiktionary (one-time, creates cache)
python src/training/data_generators/extract_wiktionary_cache.py

# Generate Phase 3 math (reusable for any experiment)
python src/training/data_generators/generate_phase3_math.py
```

### As Module Import

```python
from src.models.bdh_metrics import BDHMetrics
from src.training.data_generators import LITERATURE_DIR, PHILOSOPHY_DIR

# Use in any experiment
metrics = BDHMetrics(my_model)
stats = metrics.compute_layer_statistics(batch)
```

## Content Sources (Already Curated)

Located in `training-datasets/pedagogies/sources/`:

**Philosophy** (6 texts, 5.2MB total):
- Leviathan (Hobbes) - 2.4M - Political philosophy
- The Republic (Plato) - 1.2M - Justice and governance
- Problems of Philosophy (Russell) - 830K - Epistemology
- Meditations (Marcus Aurelius) - 397K - Stoicism
- The Prince (Machiavelli) - 282K - Statecraft
- Nicomachean Ethics (Aristotle) - 86K - Virtue ethics

**Science** (4 texts, 4.4MB total):
- Galileo's Dialogue - 1.9M - Copernican astronomy
- Origin of Species (Darwin) - 1.3M - Evolution theory
- Expression of Emotions (Darwin) - 929K - Psychology
- Voyage of the Beagle - 316K - Scientific observation

**Literature** (10+ classic works from Project Gutenberg)

## Performance Metrics

**CS Generator** (with multiprocessing):
- **Before**: Sequential, ~4+ hours for 8,334 iterations
- **After**: 48 workers, ~15-30 minutes
- **Speedup**: ~10-15x faster

**Technique**:
```python
@lru_cache(maxsize=1000)  # Each man page fetched once
def get_man_page(topic: str) -> str:
    ...

with Pool(processes=cpu_count()) as pool:
    pool.imap_unordered(_generate, args, chunksize=10)
```

## Next Steps

### For 500M Experiments

1. **Import generators**:
   ```python
   from src.training.data_generators import generate_phase3_math
   ```

2. **Adjust iteration counts** (example for 500M):
   ```python
   # Scale down from 1B experiment
   generate_phase3_math(num_iterations=1000)  # vs 2500 for 1B
   ```

3. **Use same content sources** (philosophy, science, literature)

4. **Apply same metrics**:
   ```python
   from src.models.bdh_metrics import BDHMetrics
   ```

### Future Improvements

- [ ] Make generators fully configurable (CLI args)
- [ ] Add progress bars (tqdm)
- [ ] Add data validation functions
- [ ] Create curriculum scheduler (phase transitions)
- [ ] Add dataset statistics calculator

## References

- Original experiment: `experiments/bdh_1b/`
- BDH metrics guide: `src/models/BDH_METRICS_GUIDE.md`
- Generator README: `src/training/data_generators/README.md`
- Dashboard: `src/utils/dashboard/`

---

**Extracted by**: Claude Code
**Date**: 2025-11-06
**Reusable for**: Any BDH experiment at any scale
