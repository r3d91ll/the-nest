# Data Sources: BDH_Paper_256-L0

**Status**: Reusing control experiment data
**Dataset Size**: ~50MB (3 phase curriculum files)

---

## Dataset Reuse Strategy

This experiment uses **identical data** to the control experiment (BDH_Paper_500M).

**Rationale**:
- Fair comparison requires identical training data
- Only variable is Layer 0 top-k constraint
- Curriculum already validated in control

---

## Three-Phase Liberal Education Curriculum

### Phase 1: Foundations (40,000 iterations)
**File**: `phase1/curriculum.jsonl` (symlinked from BDH_Paper_500M)

**Content**:
- Level 0: Phonics, syllabification, basic arithmetic
- Level 1: Vocabulary building, simple grammar, math operations
- Level 2: Sentence structure, word problems, logical reasoning

**Sources**:
- Webster's Dictionary entries (syllabification)
- Simple English Wikipedia (readability-scored)
- GSM8K (grade school math)
- Children's literature corpus

### Phase 2: Liberal Arts (35,000 iterations)
**File**: `phase2/curriculum.jsonl` (symlinked from BDH_Paper_500M)

**Content**:
- Level 3: Philosophy, history, literary analysis
- Level 4: Scientific reasoning, programming concepts
- Level 5: Creative writing, ethical dilemmas

**Sources**:
- Project Gutenberg (literature)
- Stanford Encyclopedia of Philosophy
- Simple Science corpus
- Python/JavaScript code examples

### Phase 3: Advanced Synthesis (25,000 iterations)
**File**: `phase3/curriculum.jsonl` (symlinked from BDH_Paper_500M)

**Content**:
- Level 6: Cross-disciplinary integration
- Advanced: Research-level reasoning tasks

**Sources**:
- Academic paper abstracts
- Multi-domain reasoning tasks
- Advanced mathematics
- Cross-domain synthesis problems

---

## Setup Instructions

```bash
# Symlink to control experiment data (identical curriculum)
cd /home/todd/olympus/models/BDH/experiments/BDH_Paper_256-L0/data
ln -s ../../BDH_Paper_500M/data/phase1 phase1
ln -s ../../BDH_Paper_500M/data/phase2 phase2
ln -s ../../BDH_Paper_500M/data/phase3 phase3

# Verify symlinks
ls -la
# Should show: phase1 -> ../../BDH_Paper_500M/data/phase1
```

---

## Data Statistics

**Phase 1** (Foundations):
- ~15,000 training examples
- Cycled for 40,000 iterations
- Focus: Literacy and numeracy primitives

**Phase 2** (Liberal Arts):
- ~12,000 training examples
- Cycled for 35,000 iterations
- Focus: Cross-domain reasoning

**Phase 3** (Advanced Synthesis):
- ~8,000 training examples
- Cycled for 25,000 iterations
- Focus: Multi-domain integration

**Total**: ~35,000 unique examples, 100,000 iterations

---

## Key Characteristics

**Byte-Level Encoding**:
- Vocabulary size: 256 (0-255)
- No tokenizer needed
- Direct character encoding

**Curriculum Difficulty**:
- Progressive complexity across phases
- Within-phase level gradations (0-6)
- Designed for compositional learning

**Why This Data Tests the Hypothesis**:
- Diverse domains require diverse primitives
- Curriculum forces primitive reuse (similar patterns across domains)
- Progressive difficulty tests compositional building

---

## Validation

**Data Quality Checks**:
- [x] All curriculum files exist in BDH_Paper_500M
- [ ] Symlinks created successfully
- [ ] Training script can load from symlinked paths
- [ ] Curriculum phases load correctly

**Expected Behavior**:
- Training script loads via relative paths
- No data duplication (disk space efficient)
- Identical data guarantees fair comparison
