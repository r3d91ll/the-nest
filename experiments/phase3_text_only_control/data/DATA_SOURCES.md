# Phase 3 Dataset: Text-Only Control

**Total Samples**: ~45,000 (vs 239,205 in Phase 1/2)
**Modalities**: Text only (no audio, no images)
**Purpose**: Control experiment to isolate multimodal complexity effects

## Dataset Composition

### Text Sources

#### 1. Arithmetic (Level 1-2) - ~25,000 samples

**Source**: Same as Phase 1/2, but text-only
**Location**: `../../data/processed/arithmetic/`

**Level 1: Single-digit** (~10,000 samples)
- Addition: `3 + 4 = 7`
- Subtraction: `9 - 2 = 7`
- Multiplication: `6 * 7 = 42`
- Division: `8 / 2 = 4`

**Level 2: Multi-digit** (~15,000 samples)
- Two-digit: `23 + 45 = 68`
- Three-digit: `123 + 456 = 579`
- Mixed operations: `12 * 3 + 5 = 41`

#### 2. Python Code (Level 3-6) - ~20,000 samples

**Source**: Same as Phase 1/2
**Location**: `../../data/processed/python_code/`

**Level 3: Simple Functions** (~5,000 samples)
```python
def add(a, b):
    return a + b
```

**Level 4: Control Flow** (~5,000 samples)
```python
def max(a, b):
    if a > b:
        return a
    return b
```

**Level 5: Data Structures** (~5,000 samples)
```python
def reverse_list(lst):
    return lst[::-1]
```

**Level 6: Algorithms** (~5,000 samples)
```python
def fibonacci(n):
    if n <= 1:
        return n
    return fibonacci(n-1) + fibonacci(n-2)
```

#### 3. IPA Text (Subset, no audio) - Included in above

**Source**: IPA symbols as TEXT, audio spectrograms REMOVED
**Location**: Mixed into arithmetic and Python samples

**Examples**:
- `cat /k/ /æ/ /t/`
- `dog /d/ /ɔ/ /g/`
- `python /p/ /aɪ/ /θ/ /ə/ /n/`

**Note**: IPA phonetic symbols are kept as text tokens, but the corresponding audio spectrograms are NOT included in training.

## What's EXCLUDED (vs Phase 1/2)

### ❌ Audio Modality - 164,205 samples REMOVED

1. **ESC-50**: ~500 environmental sound spectrograms
2. **LibriSpeech**: ~28,539 speech spectrograms
3. **Phonetics**: ~135,166 IPA audio spectrograms

**Removal Method**: Simply don't load these datasets in the dataloader

### ❌ Image Modality - 30,000 samples REMOVED

1. **COCO Captions**: ~30,000 image pixel patches

**Removal Method**: Don't load COCO dataset

## Data Statistics

| Category | Phase 1/2 (Multimodal) | Phase 3 (Text-only) | Reduction |
|----------|------------------------|---------------------|-----------|
| **Text** | 45,000 | 45,000 | 0% (kept all) |
| **Audio** | 164,205 | 0 | -100% |
| **Image** | 30,000 | 0 | -100% |
| **Total** | 239,205 | 45,000 | **-81.2%** |

## Train/Val Split

**Strategy**: Same 80/20 split as Phase 1/2

| Split | Samples | Percentage |
|-------|---------|------------|
| Train | ~36,000 | 80% |
| Val | ~9,000 | 20% |

## Dataloader Configuration

### Text-Only Loader Implementation

```python
class TextOnlyDataset:
    """Loads only text samples, excludes audio and images"""

    sources = [
        ('text', 'arithmetic_level1', 10000),
        ('text', 'arithmetic_level2', 15000),
        ('text', 'python_level3', 5000),
        ('text', 'python_level4', 5000),
        ('text', 'python_level5', 5000),
        ('text', 'python_level6', 5000),
    ]

    # Uniform sampling: 1/6 probability per source
    # (vs 1/10 in Phase 1/2 multimodal)
```

### Sampling Strategy

**Uniform Distribution**: Each text source has equal probability (1/6)

| Source | Samples | Probability | Expected per Batch |
|--------|---------|-------------|--------------------|
| Arithmetic L1 | 10k | 16.7% | ~1 in 6 |
| Arithmetic L2 | 15k | 16.7% | ~1 in 6 |
| Python L3 | 5k | 16.7% | ~1 in 6 |
| Python L4 | 5k | 16.7% | ~1 in 6 |
| Python L5 | 5k | 16.7% | ~1 in 6 |
| Python L6 | 5k | 16.7% | ~1 in 6 |

**Note**: Despite different source sizes, uniform sampling ensures balanced representation.

## Data Format

### Input Format (Byte-level)

All text encoded as UTF-8 bytes (vocab_size=256)

**Examples**:
```python
# Arithmetic
"3 + 4 = 7" → [51, 32, 43, 32, 52, 32, 61, 32, 55]

# Python
"def add(a, b):" → [100, 101, 102, 32, 97, 100, 100, ...]

# IPA Text
"cat /k/ /æ/ /t/" → [99, 97, 116, 32, 47, 107, 47, 32, ...]
```

### Sequence Length

**Block size**: 256 tokens (same as Phase 1/2)

**Handling**:
- Sequences > 256: Truncate
- Sequences < 256: Pad with zeros

## Data Preparation Steps

### 1. Verify Existing Datasets

```bash
# Check arithmetic data
ls -lh data/processed/arithmetic/
# Expected: ~25k samples total

# Check Python code data
ls -lh data/processed/python_code/
# Expected: ~20k samples total

# Check IPA text (no audio)
ls -lh data/processed/ipa_text/
# Expected: IPA symbols as text
```

### 2. Create Symlinks

```bash
cd experiments/phase3_text_only_control/data/
ln -s ../../../data/processed/arithmetic processed/arithmetic
ln -s ../../../data/processed/python_code processed/python_code
ln -s ../../../data/processed/ipa_text processed/ipa_text
```

### 3. Verify Sample Counts

```python
# Count samples per source
import os
from pathlib import Path

data_dir = Path("data/processed")
for source in ["arithmetic", "python_code", "ipa_text"]:
    path = data_dir / source
    if path.exists():
        count = len(list(path.glob("*.txt")))
        print(f"{source}: {count} samples")
```

## Expected Training Characteristics

### Convergence Speed

**Prediction**: 2-3x faster than Phase 1/2
- Reason: 81% fewer samples (45k vs 239k)
- Iterations to convergence: ~3k-5k (vs ~8k-10k multimodal)

### Loss Dynamics

**Initial Loss**: ~3.5-4.0 (entropy of byte distribution)

**Convergence Target (90%)**:
- Train loss: ~0.35-0.40 (10% of initial)
- Val loss: ~0.5-0.7 (expected gap due to smaller dataset)

**Grokked Target**:
- Train loss: <0.1
- Val loss: <0.2
- Gap: <0.05

### Memory Usage

**Reduced by ~81%** (fewer samples to cache)
- Phase 1/2: ~239k samples in memory
- Phase 3: ~45k samples in memory
- Expected: ~2-3 GB RAM (vs ~10-12 GB multimodal)

## Comparison to Phase 1/2

| Aspect | Phase 1/2 (Multimodal) | Phase 3 (Text-only) | Difference |
|--------|------------------------|---------------------|------------|
| **Total samples** | 239,205 | 45,000 | -81.2% |
| **Modalities** | 3 (text, audio, image) | 1 (text) | -66.7% |
| **Text samples** | 45,000 | 45,000 | 0% |
| **Audio samples** | 164,205 | 0 | -100% |
| **Image samples** | 30,000 | 0 | -100% |
| **Sources** | 10 | 6 | -40% |
| **Sampling prob** | 1/10 per source | 1/6 per source | +66.7% per text source |
| **Expected convergence** | ~8k-10k iters | ~3k-5k iters | -50% |

## Validation Strategy

### Pre-Training Checks

1. ✅ Verify all text datasets exist
2. ✅ Confirm audio datasets are NOT loaded
3. ✅ Confirm image datasets are NOT loaded
4. ✅ Validate sample counts match expectations
5. ✅ Test dataloader produces only text samples

### Runtime Checks

1. Monitor modality distribution in metrics.jsonl
   - Should show: `{"text": 1.0, "audio": 0.0, "image": 0.0}`
2. Verify GPU memory usage is lower than Phase 1/2
3. Confirm iteration speed is 2-3x faster

## Notes

- **IPA audio removal**: We keep IPA symbols as text but exclude the audio spectrograms
- **Dataset reuse**: Same text data as Phase 1/2, ensuring apple-to-apples comparison
- **No new data generation**: All data already exists from Phase 1/2 preprocessing
- **Symlinks only**: No data copying, saves disk space

## Related Files

- `../../src/data/text_only_dataloader.py` (to be created)
- `../../src/data/unified_dataloader.py` (Phase 1/2 reference)
- `../../data/processed/` (source data directory)
