# Phase 2 Grokking Study - Setup Status

**Created**: 2025-11-02
**GPU Reserved**: cuda:1 (GPU1)
**Dashboard Port**: 8051
**Status**: Design Complete, Data Acquisition Pending

---

## Completed ✅

### 1. Folder Structure
```
phase2_grokking_study/
├── README.md              ✅ Comprehensive experiment documentation
├── SETUP_STATUS.md        ✅ This file
├── code/                  ✅ Created (empty - awaiting scripts)
├── data/
│   └── DATA_SOURCES.md    ✅ Dataset documentation (references central training-datasets/)
└── runs/                  ✅ Created (for experiment runs)

Central datasets location (outside experiment folder):
/home/todd/olympus/models/BDH/training-datasets/
├── arc/                   ✅ Already exists
├── os_commands/           ⏳ To be downloaded
├── arithmetic/            ⏳ To be generated
├── python_examples/       ⏳ To be generated
└── multimodal/            ⏳ To be organized (or reference phase1)
```

### 2. Documentation
- ✅ **README.md**: Complete experimental design (UPDATED 2025-11-02)
  - Research question and hypothesis
  - Cross-modal reasoning pedagogy
  - **Unified dataset approach** with curriculum sampling weights
  - Two-phase training (95% convergence + cycles)
  - Grokking detection criteria (5 metrics)
  - Rapid progression curriculum (arithmetic → calculus)
  - Dataset composition and sources
  - Hardware configuration
  - Expected outcomes

- ✅ **DATA_SOURCES.md**: Complete dataset documentation
  - ARC puzzles source and format
  - OS commands sources (Kaggle + HuggingFace)
  - Integration with phase1 multimodal data
  - Train/val split strategy (80/20)
  - Processing requirements

### 3. Dashboard Integration
- ✅ **Verified Compatible**: Existing dashboard supports any experiment with:
  - `runs/EXPERIMENT_NAME/metrics.jsonl`
  - Standard metrics format
  - Can launch with: `python live_monitor.py --experiment phase2_grokking_study/runs/RUN_NAME --port 8051`

### 4. Centralized Utilities
- ✅ Available from `src/utils/`:
  - `add_clean_start_argument()`
  - `handle_clean_start()`
  - `generate_experiment_readme()`
  - `update_readme_section()`

---

## Pending ⏳

### Data Acquisition (Central Location: `/home/todd/olympus/models/BDH/training-datasets/`)

#### 1. ARC Puzzles
**Status**: ✅ Already Downloaded
**Location**: `/home/todd/olympus/models/BDH/training-datasets/arc/`
**Action**: Process to tokenized format (28×28, 0-9), split into 6 equal parts

#### 2. OS Commands - Linux/macOS
**Status**: Not Downloaded
**Source**: Kaggle (requires Kaggle API)
**Action Required**:
```bash
cd /home/todd/olympus/models/BDH/training-datasets
mkdir -p os_commands/linux_macos
cd os_commands/linux_macos
kaggle datasets download -d vaibhavdlights/linuxcmdmacos-commands
unzip linuxcmdmacos-commands.zip
```

#### 3. OS Commands - Unix
**Status**: Not Downloaded
**Source**: HuggingFace
**Action Required**:
```bash
cd /home/todd/olympus/models/BDH/training-datasets/os_commands
python -c "from datasets import load_dataset; ds = load_dataset('harpomaxx/unix-commands'); ds.save_to_disk('unix/')"
```

#### 4. Arithmetic Examples
**Status**: Not Generated
**Action Required**:
```bash
cd /home/todd/olympus/models/BDH/training-datasets
mkdir arithmetic
# Generate with script: generate_arithmetic_dataset.py
```

#### 5. Python Math Examples
**Status**: Not Generated
**Action Required**:
```bash
cd /home/todd/olympus/models/BDH/training-datasets
mkdir python_examples
# Generate with script: generate_python_math_examples.py
```

#### 6. Multimodal Data (Phase1)
**Status**: In phase1 processed data
**Location**: `experiments/phase1_text_enrichment/data/processed/`
**Action**: Training script references this location directly

### Data Processing

#### 1. ARC Processing Script
**Status**: Not Created
**Requirements**:
- Read ARC JSON format
- Convert to 28×28 grids (already compatible)
- Tokenize to 0-9 values
- Save in format compatible with existing data loader
- Train/val split (80/20)

#### 2. OS Commands Processing Script
**Status**: Not Created
**Requirements**:
- Parse command datasets (CSV/JSON/Parquet)
- Extract: command, description, examples, outputs
- Format as text sequences
- Tokenize for training
- Train/val split (80/20)

#### 3. Unified Dataset Generator
**Status**: Not Created
**Requirements**:
- Merge all datasets (ARC + OS + Phase1 multimodal + rapid progression math)
- **Load all 6 levels simultaneously** (not sequential)
- Dataset composition per level:
  - Level 0: Arithmetic fundamentals + ARC (1/6) + audio + images
  - Level 1: Multi-digit ops + OS commands (start) + ARC (1/6) + audio + images
  - Level 2: Pre-algebra + Python + OS commands + ARC (1/6) + audio + images
  - Level 3: Algebra + Python + OS commands (complete) + ARC (1/6) + audio + images
  - Level 4: Pre-calculus + Python + ARC (1/6) + audio + images
  - Level 5: Calculus/Statistics + Python + ARC (1/6) + audio + images
- **100% of ARC dataset** distributed equally across levels (~200 puzzles each)
- Generate train/val splits (80/20)
- Implement `UnifiedCurriculumDataLoader` with curriculum weights

### Training Scripts

#### 1. Main Training Script
**Status**: Not Created
**Filename**: `code/train_grokking.py`
**Requirements**:
- Import model from phase1
- Use `UnifiedCurriculumDataLoader` (loads all 6 levels at initialization)
- Implement Phase 1 (curriculum weight progression to 95% on full dataset)
- Implement Phase 2 (50 cycles max of curriculum weight progression)
- **NO level advancement** - continuous sampling based on weights
- Grokking detection logic (GrokkingDetector class)
- Train/val evaluation on **ENTIRE unified dataset**
- Metrics logging (train_loss, val_loss, gap, grokking_score, current_weights)
- Checkpoint saving
- README auto-generation

#### 2. Grokking Detector Module
**Status**: Not Created
**Filename**: `code/grokking_detector.py`
**Requirements**:
- Track loss histories (train, val, gap)
- Implement 5 detection criteria
- Calculate grokking score (3/5 threshold)
- Return diagnostic information

#### 3. Launch Script
**Status**: Not Created
**Filename**: `launch_with_dashboard.sh`
**Requirements**:
- Launch training on GPU1
- Launch dashboard on port 8051
- Handle clean-start flag
- Background execution with logging
- Process management (PIDs, status)

---

## Hardware Status

### GPU Allocation
- **GPU0**: Phase 1 training (PID 560424, ~28% complete, Level 5)
- **GPU1**: ✅ Available (idle, 18MB used) - RESERVED for grokking study
- **GPU2**: System display + applications

### Memory & Compute
- **Total RAM**: 256GB (sufficient)
- **GPU1 Memory**: 49,140 MB available
- **Storage**: Adequate for additional datasets

---

## Next Steps (Priority Order)

1. **Download Datasets** (can be done in parallel):
   - [ ] ARC puzzles (simple wget)
   - [ ] Kaggle OS commands (need API setup)
   - [ ] HuggingFace Unix commands (need datasets library)
   - [ ] Symlink phase1 data

2. **Create Data Processing Scripts**:
   - [ ] `code/process_arc.py`
   - [ ] `code/process_os_commands.py`
   - [ ] `code/create_combined_dataset.py`

3. **Run Data Processing**:
   - [ ] Process ARC → tokenized format
   - [ ] Process OS commands → text sequences
   - [ ] Generate combined train/val splits
   - [ ] Verify dataset composition matches design

4. **Create Training Infrastructure**:
   - [ ] `code/grokking_detector.py`
   - [ ] `code/train_grokking.py`
   - [ ] `launch_with_dashboard.sh`

5. **Test & Validate**:
   - [ ] Test data loading
   - [ ] Test grokking detector logic
   - [ ] Dry-run training for 100 iterations
   - [ ] Verify dashboard integration
   - [ ] Verify metrics logging

6. **Launch Experiment**:
   - [ ] Full Phase 1 training (curriculum to 95%)
   - [ ] Transition to Phase 2 (cycles)
   - [ ] Monitor for grokking detection
   - [ ] Document results

---

## Dashboard Usage

Once training starts, monitor with:

```bash
# From BDH/dashboard directory
source ../venv/bin/activate
python live_monitor.py --experiment phase2_grokking_study/runs/RUN_NAME --port 8051

# View at: http://localhost:8051
```

**Features Available**:
- Real-time loss curves (train + val + gap)
- System resources (GPU, CPU, RAM)
- Cross-modal alignment metrics
- **Curriculum weight progression** (sampling distribution over 6 levels)
- Grokking detection status
- README display

---

## Notes

1. **CRITICAL - Unified Dataset Approach** (Corrected 2025-11-02):
   - ❌ WRONG: Train Level 0 to 95% convergence → advance to Level 1 → etc.
   - ✅ CORRECT: Load all 6 levels → sample according to curriculum weights → measure convergence on entire dataset
   - **Levels are SAMPLING DISTRIBUTIONS, not training phases**
   - Curriculum weights shift progressively: `[0.40, 0.30, 0.20, 0.10, 0.00, 0.00]` → `[0.10, 0.10, 0.15, 0.20, 0.20, 0.25]`
   - Convergence measured on FULL unified dataset, not per-level metrics

2. **Comparison to Phase1**: This experiment uses the SAME model architecture (403M params) but:
   - **CORRECT unified dataset approach** (Phase1 used WRONG sequential approach)
   - Higher convergence threshold (95% vs 50-80%)
   - Additional datasets (ARC + OS commands + rapid progression math)
   - Extended training (up to 50 cycles)
   - Grokking-focused metrics

3. **Rapid Progression Curriculum**:
   - Level 0-1: Foundational primitives (arithmetic, OS, visual reasoning)
   - Level 2-3: Abstraction with Python (pre-algebra → algebra)
   - Level 4-5: Advanced math (pre-calculus → calculus/statistics)
   - **100% of ARC dataset** distributed equally across all 6 levels (~200 puzzles each)

4. **Time Estimate**:
   - Phase 1: ~2-3 days (similar to phase1)
   - Phase 2: Up to 38-40 days (MAX_CYCLES=50)
   - Early stopping possible if grokking detected

5. **ARC Validation Impact**: Since ARC is now in training data, we cannot use it for validation. Need alternative visual reasoning benchmark for final evaluation (e.g., RAVEN, I-RAVEN, or other abstract reasoning tasks).

6. **Resource Sharing**: GPU0 and GPU1 can run simultaneously without conflict.
