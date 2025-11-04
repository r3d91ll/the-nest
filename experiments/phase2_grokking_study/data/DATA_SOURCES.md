# Data Sources for Grokking Study

**IMPORTANT - Central Dataset Organization:**
- All actual datasets stored in: `/home/todd/olympus/models/BDH/training-datasets/`
- This file (`DATA_SOURCES.md`) documents what datasets are used and how
- Training scripts import from central `training-datasets/` directory
- **Benefits**: Reusability across experiments, no duplication, clear separation

---

## Datasets Required

### 1. ARC Puzzles (NEW - Moved from Validation)
**Purpose**: Visual reasoning, pattern transformations, logical rules

**Source**: ARC Benchmark (Abstraction and Reasoning Corpus)
- Repository: https://github.com/fchollet/ARC
- Direct download: https://github.com/fchollet/ARC-AGI/archive/refs/heads/master.zip

**Format**: JSON files with input/output grid pairs
**Encoding**: 28×28 grids, 0-9 values (already compatible)
**Central Location**: `/home/todd/olympus/models/BDH/training-datasets/arc/` ✅ (Already exists!)

**Processing**: Convert JSON to tokenized sequences matching existing format
**Experiment Reference**: Training script imports from central `training-datasets/arc/`

---

### 2. OS Commands - Linux/macOS (NEW)
**Purpose**: Practical reasoning, sequential logic, OS navigation skills

**Source**: Kaggle - vaibhavdlights/linuxcmdmacos-commands
- URL: https://www.kaggle.com/datasets/vaibhavdlights/linuxcmdmacos-commands

**Format**: CSV/JSON with command, description, examples
**Central Location**: `/home/todd/olympus/models/BDH/training-datasets/os_commands/linux_macos/`

**Processing**: Extract command syntax, descriptions, usage examples as text sequences
**Experiment Reference**: Training script imports from central `training-datasets/os_commands/`

---

### 3. OS Commands - Unix (NEW)
**Purpose**: Complementary OS command reference

**Source**: HuggingFace - harpomaxx/unix-commands
- URL: https://huggingface.co/datasets/harpomaxx/unix-commands

**Format**: Parquet/CSV with command reference
**Central Location**: `/home/todd/olympus/models/BDH/training-datasets/os_commands/unix/`

**Processing**: Extract and combine with Linux/macOS commands dataset
**Experiment Reference**: Training script imports from central `training-datasets/os_commands/`

---

### 4. Arithmetic Examples (NEW - Generated)
**Purpose**: Foundational mathematical primitives for Levels 0-1

**Source**: Generated programmatically
**Format**: Text sequences with problems and solutions
**Central Location**: `/home/todd/olympus/models/BDH/training-datasets/arithmetic/`

**Content**:
- Level 0: Single-digit operations (e.g., "2 + 3 = 5", "7 - 4 = 3")
- Level 1: Multi-digit operations, multiplication tables, division

**Experiment Reference**: Training script imports from central `training-datasets/arithmetic/`

---

### 5. Python Math Examples (NEW - Generated)
**Purpose**: Teaching coding alongside mathematics for Levels 2-5

**Source**: Generated programmatically
**Format**: Python code snippets with mathematical concepts
**Central Location**: `/home/todd/olympus/models/BDH/training-datasets/python_examples/`

**Content**:
- Level 2: Pre-algebra (variables, expressions, simple functions)
- Level 3: Algebra (equations, transformations)
- Level 4: Pre-calculus (trig, exponentials, sequences)
- Level 5: Calculus/Statistics (derivatives, integrals, stats)

**Experiment Reference**: Training script imports from central `training-datasets/python_examples/`

---

### 6. Multimodal Data (EXISTING - From Phase 1)
**Purpose**: Grounding, multimodal understanding

**Source**: Already processed in phase1_text_enrichment
- COCO 2017 images (28×28, 0-9 encoding)
- MS COCO captions
- LibriSpeech audio (28×28 mel-spectrograms, 0-9)
- ESC-50 environmental sounds
- Speech transcripts

**Central Location**: `/home/todd/olympus/models/BDH/training-datasets/multimodal/` (or reference phase1 processed data)

**Processing**: Reuse existing preprocessed data
**Experiment Reference**: Training script imports from phase1 processed data or central location

---

## Dataset Integration Plan

### CRITICAL: Unified 6-Level Dataset Approach

**All levels loaded simultaneously** - no sequential advancement. Curriculum weights determine sampling probability.

### Unified Dataset Composition:

#### Level 0: Foundational Logic (Preschool)
- **Arithmetic**: Single-digit addition, subtraction, counting (NEW)
- **Visual Reasoning**: 1/6 of ARC benchmark (~200 puzzles)
- **Audio**: LibriSpeech + ESC-50
- **Images**: COCO 2017
- **Text**: COCO captions + transcripts

#### Level 1: Building Complexity (Kindergarten)
- **Arithmetic**: Multi-digit operations, multiplication tables (NEW)
- **OS Operations**: Linux/macOS + Unix commands START (NEW)
- **Visual Reasoning**: 1/6 of ARC benchmark (~200 puzzles)
- **Audio**: LibriSpeech + ESC-50
- **Images**: COCO 2017
- **Text**: COCO captions + transcripts

#### Level 2: Abstraction with Code (Elementary)
- **Math + Code**: Pre-algebra demonstrated with Python (NEW)
- **OS Operations**: Advanced command patterns CONTINUE (NEW)
- **Visual Reasoning**: 1/6 of ARC benchmark (~200 puzzles)
- **Audio**: LibriSpeech + ESC-50
- **Images**: COCO 2017
- **Text**: COCO captions + transcripts + Python examples

#### Level 3: Symbolic Manipulation (Middle School)
- **Math + Code**: Algebra with Python (NEW)
- **OS Operations**: Scripting and automation COMPLETE (NEW)
- **Visual Reasoning**: 1/6 of ARC benchmark (~200 puzzles)
- **Audio**: LibriSpeech + ESC-50
- **Images**: COCO 2017
- **Text**: COCO captions + transcripts + Python examples

#### Level 4: Advanced Math (High School)
- **Math + Code**: Pre-calculus with Python (NEW)
- **Visual Reasoning**: 1/6 of ARC benchmark (~200 puzzles)
- **Audio**: LibriSpeech + ESC-50
- **Images**: COCO 2017
- **Text**: COCO captions + transcripts + Python examples

#### Level 5: Higher-Order Math (College)
- **Math + Code**: Calculus & Statistics with Python (NEW)
- **Visual Reasoning**: 1/6 of ARC benchmark (~200 puzzles)
- **Audio**: LibriSpeech + ESC-50
- **Images**: COCO 2017
- **Text**: COCO captions + transcripts + Python examples

### Key Distribution Facts:
- **100% of ARC dataset** in training (~1,200 puzzles total)
- **Equal ARC distribution**: 1/6 per level (~200 puzzles each)
- **OS commands**: Levels 1-3 only
- **Math progression**: Arithmetic (L0-L1) → Pre-algebra (L2) → Algebra (L3) → Pre-calculus (L4) → Calculus (L5)
- **Python code**: Levels 2-5 (teaching coding alongside math)

---

## Processing Status

**Central Training Datasets** (`/home/todd/olympus/models/BDH/training-datasets/`):

**Data Acquisition:**
- [x] ARC puzzles ✅ (Already exists in `training-datasets/arc/`)
- [ ] Download Linux/macOS commands → `training-datasets/os_commands/linux_macos/`
- [ ] Download Unix commands → `training-datasets/os_commands/unix/`
- [ ] Generate arithmetic examples → `training-datasets/arithmetic/`
- [ ] Generate Python + math examples → `training-datasets/python_examples/`
- [ ] Verify multimodal data location (COCO, LibriSpeech, ESC-50)

**Data Processing:**
- [ ] Process ARC puzzles to tokenized format (split into 6 equal parts) in `training-datasets/arc/processed/`
- [ ] Process OS commands to text sequences in `training-datasets/os_commands/processed/`
- [ ] Generate arithmetic training examples in `training-datasets/arithmetic/`
- [ ] Generate Python code examples in `training-datasets/python_examples/`
- [ ] Generate train/val split (80/20) for ALL datasets
- [ ] Verify dataset balance and token counts across all 6 levels

**Experiment Integration** (`experiments/phase2_grokking_study/`):
- [ ] Implement `UnifiedCurriculumDataLoader` class that imports from `training-datasets/`
- [ ] Verify all dataset paths point to central `training-datasets/`
- [ ] Test data loading from central location

---

## Notes

1. **CRITICAL - Unified Dataset Approach**:
   - **All 6 levels loaded simultaneously** at training start
   - Curriculum weights determine sampling probability: `[0.40, 0.30, 0.20, 0.10, 0.00, 0.00]` → `[0.10, 0.10, 0.15, 0.20, 0.20, 0.25]`
   - ❌ WRONG: Train L0 to convergence → switch to L1
   - ✅ CORRECT: Sample from all levels according to weights, measure convergence on entire dataset

2. **Rapid Progression Pedagogy**:
   - **Foundational primitives** (L0-L1): Arithmetic, OS operations, visual reasoning establish core logic
   - **Acceleration** (L2-L5): Pre-algebra → Calculus enabled by strong foundations
   - **Code as notation** (L2-L5): Teaching Python alongside math for abstraction

3. **ARC Distribution**:
   - **100% of ARC in training** (~1,200 puzzles total)
   - **Equal reinforcement**: 1/6 per level (~200 puzzles each)
   - **NOT 20/80 split** - entire dataset used for equal visual reasoning exposure
   - **Validation impact**: Need alternative visual reasoning benchmark (e.g., RAVEN, I-RAVEN)

4. **OS Commands Format**:
   ```
   COMMAND: <command_syntax>
   DESCRIPTION: <what_it_does>
   EXAMPLE: <usage_example>
   OUTPUT: <typical_output>
   ```

5. **Cross-Modal Reasoning Insight**:
   - ARC (visual patterns) + OS commands (sequential logic) + Arithmetic (foundational logic) + Audio (temporal reasoning)
   - All teach the SAME underlying reasoning primitives in different modalities
   - Model learns: "reasoning patterns are universal across modalities"

6. **Train/Val Split**:
   - Must split BEFORE processing to ensure no data leakage
   - 80/20 split applied to ALL levels (not just per-level)
   - Validation set measures generalization across entire unified dataset
