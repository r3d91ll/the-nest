# Data Generators

Reusable data generation infrastructure for BDH training.

## Overview

These generators create training iterations for multi-domain pedagogical curriculum training. They are model-size agnostic and can be used for any BDH experiment.

## Generators

### Wiktionary Processing

**`extract_wiktionary_cache.py`**
- Extracts vocabulary from Wiktionary XML dump
- Creates reusable `wiktionary_cache.json`
- **Fixed**: Namespace filtering (only `<ns>0</ns>` main articles)
- Output: ~50K-100K English word entries with syllabification, IPA, definitions
- Runtime: 30-60 minutes (one-time)

### Phase 2: Elementary (Foundations)

**`generate_phase2_content.py`**
- 2-way interleaved curriculum (language/math)
- Alternates every 100 iterations
- **Includes preambles**: 1.2KB primitives prepended to content
- Language: Basic vocabulary with definitions, syllabification, IPA
- Math: Addition, subtraction, multiplication, division

### Phase 3: Middle School

**`generate_phase3_language.py`**
- Advanced vocabulary (3+ syllables, complex definitions)
- 80 words per iteration
- **NO preamble** (tests Hebbian weight locking)

**`generate_phase3_math.py`**
- Pre-algebra, algebra, geometry
- Linear equations, systems, quadratics, word problems

**`generate_cs_content.py`**
- **48-worker parallel processing** (multiprocessing + LRU cache)
- Real man pages via manwrapper approach
- Phase 3: Simplified man pages (NAME, SYNOPSIS, DESCRIPTION, EXAMPLES)
- Phase 4: Full man pages + algorithms
- Phase 5: Advanced algorithms + LFS/BLFS sections

### Phase 4 & 5: High School & College

**`generate_phase4_5_language.py`**
- **Phase 4**: Literature + introductory philosophy (6 sources)
  - Literature: Pride and Prejudice, Sherlock Holmes, Dracula
  - Philosophy: The Prince, Meditations, Nicomachean Ethics
- **Phase 5**: Dense philosophy + science (6 sources)
  - Philosophy: Leviathan, The Republic, Problems of Philosophy
  - Science: Galileo's Dialogue, Origin of Species, Expression of Emotions

**`generate_phase4_5_math.py`**
- **Phase 4**: Pre-calculus, early calculus
- **Phase 5**: Advanced calculus, differential equations, series

### PDF Extraction

**`extract_pdf_to_text.py`**
- PyMuPDF-based text extraction
- Use for programming books (JavaScript, Python for Kids, etc.)

## Performance Optimizations

### Multiprocessing (CS Generator)

```python
from multiprocessing import Pool, cpu_count
from functools import lru_cache

@lru_cache(maxsize=1000)
def get_man_page(topic: str) -> str:
    # Each man page fetched only once, cached across all workers
    ...

# 48 parallel workers on Threadripper
with Pool(processes=cpu_count()) as pool:
    pool.imap_unordered(_generate_single_iteration, args_list, chunksize=10)
```

**Speedup**: ~10-15x faster (4+ hours → 15-30 minutes for 8,334 CS iterations)

## Usage

### From Experiment Directory

```bash
# If running from experiments/my_experiment/data/
cd /home/todd/olympus/models/BDH
python -m src.training.data_generators.extract_wiktionary_cache
python -m src.training.data_generators.generate_phase2_content
```

### From Root Directory

```bash
cd /home/todd/olympus/models/BDH
python src/training/data_generators/generate_phase3_math.py
```

## Dependencies

**Required**:
- Standard library: `pathlib`, `random`, `subprocess`, `json`
- Multiprocessing: `multiprocessing` (for CS generator)

**Optional**:
- PyMuPDF (`fitz`): For PDF extraction
- Docling: For advanced PDF extraction (see Acheron/HADES-Lab/core/extractors/)

## Content Sources

See `/home/todd/olympus/models/BDH/training-datasets/pedagogies/sources/`:
- `literature/`: Classic novels (Project Gutenberg)
- `philosophy/`: Philosophical texts (Plato, Aristotle, Hobbes, etc.)
- `science/`: Scientific works (Darwin, Galileo)
- `programming/`: (Future) Programming intro books

## Output Format

All generators create iteration files:
- **Filename**: `iteration_{n:05d}.txt` (zero-padded 5 digits)
- **Size**: ~16KB per file (target, varies by phase)
- **Encoding**: UTF-8
- **Format**: Plain text (no markup)

## Reusability

These generators are **model-size agnostic**:
- Works for 25M, 403M, 500M, 1B+ parameter models
- Just adjust iteration counts in experiment-specific scripts
- Content difficulty scales with phases, not model size

## References

- Original development: `experiments/bdh_1b/data/`
- BDH metrics: `src/models/bdh_metrics.py`
- Dashboard: `src/utils/dashboard/`

---

**Created**: 2025-11-06 (extracted from bdh_1b experiment)
**Performance**: Multiprocessing optimized for 48-thread Threadripper
**Status**: Production-ready, reusable across experiments
