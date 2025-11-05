# Layer 0 Control Study - Data Sources

## Dataset Configuration

**Primary Source**: PostgreSQL database (bdh_phase3_pretraining)

**Iteration Order**: Symlinked from `phase3_hierarchical_curriculum/iteration_order.json`

**Critical**: Both models (control and experimental) use the EXACT SAME iteration order to ensure fair comparison.

---

## Curriculum Structure

The experiment uses the same 10,000-iteration hierarchical curriculum as all Phase 3 experiments:

### Level Distribution

| Level | Description | Sample Count | Topics |
|-------|-------------|--------------|--------|
| 0 | Foundations | 1,000 | Arithmetic primitives, byte patterns |
| 1 | Early Literacy | 1,000 | Simple text, basic patterns |
| 2 | Intermediate Reasoning | 1,000 | Structured data, JSON |
| 3 | Advanced Language | 1,000 | Shakespeare, natural language |
| 4 | Technical Domains | 1,000 | Code, shell commands |
| 5 | Cross-Modal Integration | 1,000 | Audio transcripts, multilingual |
| 6 | Abstract Reasoning I | 1,000 | ARC puzzles (simple) |
| 7 | Abstract Reasoning II | 1,000 | ARC puzzles (medium) |
| 8 | Abstract Reasoning III | 1,000 | ARC puzzles (complex) |
| 9 | Abstract Reasoning IV | 1,000 | ARC puzzles (expert) |

**Total**: 10,000 iterations

---

## Iteration Order

**File**: `iteration_order.json` (symlink)

**Generation**:
- Seed: 42 (reproducible shuffling)
- Strategy: Uniform sampling across all levels
- Fixed order: Same sequence for ALL Phase 3 experiments

**Format**:
```json
[
  {"iteration": 0, "level": 3, "idx": 127},
  {"iteration": 1, "level": 7, "idx": 45},
  ...
]
```

**Critical for Control Study**: Using the exact same iteration order eliminates curriculum sampling as a confounding variable. The ONLY difference between models is the Layer 0 constraint.

---

## Database Schema

**Table**: `phase3_curriculum_levels`

**Columns**:
- `id`: Primary key
- `level`: Curriculum level (0-9)
- `text`: Training text (byte sequence)
- `metadata`: JSON metadata (source, topic, difficulty)
- `embedding`: Optional (768-dim) semantic embedding

**Query Pattern**:
```sql
-- Fetch iteration N from curriculum
SELECT text FROM phase3_curriculum_levels
WHERE level = {iteration_order[N]['level']}
  AND id = {iteration_order[N]['idx']};
```

---

## Model Configurations

### Control (No Constraint)

```python
config = BDHConfig(
    n_layer=12,
    n_embd=1024,
    n_head=16,
    mlp_internal_dim_multiplier=128,
    vocab_size=256,
    layer0_constraint_enabled=False,  # <-- NO CONSTRAINT
    dropout=0.1
)
```

**Layer 0 Behavior**:
- All 16,384 neurons active (100%)
- Standard ReLU activation only
- No top-k selection
- Full model capacity

### Experimental (Random Top-K 256)

```python
config = BDHConfig(
    n_layer=12,
    n_embd=1024,
    n_head=16,
    mlp_internal_dim_multiplier=128,
    vocab_size=256,
    layer0_constraint_enabled=True,   # <-- CONSTRAINT ON
    layer0_strategy='random',         # Top-k selection
    dropout=0.1
)
```

**Layer 0 Behavior**:
- Only 256 neurons active (1.56% of 16,384)
- Dynamic top-k selection each forward pass
- Forces primitive bottleneck
- Compositional learning required

---

## Training Configuration

**Identical for Both Models**:

| Parameter | Value | Notes |
|-----------|-------|-------|
| Learning Rate | 3e-4 | AdamW optimizer |
| Batch Size | 1 | 403M parameters (GPU memory) |
| Optimizer | AdamW | β1=0.9, β2=0.95, weight_decay=0.1 |
| Max Iterations | 100,000 | Trip wire (auto-stop at 90% convergence) |
| Checkpoint Interval | 5,000 | Save every 5k iterations |
| Print Interval | 100 | Progress updates |
| Convergence Target | 90% | Auto-stop when reached |

**Hardware Assignment**:
- Control (No Constraint): GPU 0 (CUDA:0)
- Experimental (Random 256): GPU 1 (CUDA:1)

---

## Data Availability Verification

**Verify database**:
```bash
psql -U todd -d bdh_phase3_pretraining -c "SELECT COUNT(*) FROM phase3_curriculum_levels;"
# Expected: 10,000 rows
```

**Verify iteration order**:
```bash
ls -lh ../../phase3_hierarchical_curriculum/iteration_order.json
# Expected: ~200KB JSON file
```

**Verify PostgreSQL connection**:
```bash
psql -U todd -d bdh_phase3_pretraining -c "SELECT level, COUNT(*) FROM phase3_curriculum_levels GROUP BY level ORDER BY level;"
# Expected: 1,000 rows per level (0-9)
```

---

## Confounding Variable Control

### Variables Held Constant

✅ **Dataset**: Exact same curriculum, same iteration order
✅ **Architecture**: 12L × 1024D × 16H (403M params)
✅ **Hyperparameters**: Learning rate, batch size, optimizer
✅ **Training Procedure**: Same convergence target, checkpoint intervals
✅ **Hardware**: Comparable GPUs (both RTX 4090)
✅ **Environment**: Same PyTorch version, CUDA version

### Single Independent Variable

⚡ **Layer 0 Constraint**:
- Control: `layer0_constraint_enabled=False`
- Experimental: `layer0_constraint_enabled=True, layer0_strategy='random'`

This is a properly controlled experiment with a single variable.

---

## Expected Layer 0 Activation Patterns

### Control (No Constraint)

**Expected**:
- ~16,384 active neurons (100%) at Layer 0
- Distributed activation across all neurons
- No bottleneck, full capacity
- May learn overlapping or redundant features

### Experimental (Random 256)

**Expected**:
- Exactly 256 active neurons (1.56%) at Layer 0
- Dynamic selection (different 256 each forward pass)
- Forced primitive bottleneck
- Must learn compact, reusable features

**Measurement** (every 50 iterations):
```python
layer_activations = capture_layer_activations(model, batch_input)
# Returns: {0: 16384, 1: ..., 11: ...} for control
#          {0: 256, 1: ..., 11: ...} for experimental
```

---

## Scientific Validity

**Why This Is a Proper Control Experiment**:

1. **Single Variable**: Only Layer 0 constraint differs
2. **Identical Dataset**: Same curriculum, same order
3. **Parallel Execution**: Both run simultaneously (eliminates time-based confounds)
4. **Comparable Hardware**: Both on RTX 4090 GPUs
5. **Automated Stopping**: 90% convergence (prevents overfitting bias)
6. **Reproducible**: Fixed seed (42) for iteration order

**What This Validates**:
- Whether Layer 0 constraint improves or degrades learning
- Whether constraint is necessary for hierarchical emergence
- Whether bottleneck forces beneficial primitive learning
- Whether previous experiments (spiral, random) were comparing two good approaches or two handicapped approaches

**Next Experiments Depend on This**:
- If constraint helps → Compare strategies (spiral vs random valid)
- If constraint hurts → Abandon constraint, redesign approach
- If no difference → Investigate curriculum or architecture changes

---

## Notes

**Data Reuse**: This experiment reuses the exact same curriculum infrastructure as all Phase 3 experiments. No new data preparation needed.

**Fair Comparison**: Using identical iteration order ensures both models see the same training examples in the same sequence. Any performance difference is attributable to the Layer 0 constraint.

**Baseline for All Future Work**: This establishes the ground truth for whether the constraint hypothesis is valid. All subsequent experiments build on this foundation.
