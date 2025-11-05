# Grokking Experiment Data Sources

## Dataset Configuration

**Primary Source**: PostgreSQL database (bdh_phase3_pretraining)

**Iteration Order**: Symlinked from `phase3_hierarchical_curriculum/iteration_order.json`

## Curriculum Structure

The experiment uses the same 10,000-iteration hierarchical curriculum as the pre-training phase:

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

## Iteration Order

**File**: `iteration_order.json` (symlink)

**Generation**:
- Seed: 42 (reproducible shuffling)
- Strategy: Uniform sampling across all levels
- Fixed order: Same sequence used in all cycles

**Format**:
```json
[
  {"iteration": 0, "level": 3, "idx": 127},
  {"iteration": 1, "level": 7, "idx": 45},
  ...
]
```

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

## Starting Checkpoints

**Random Model**:
- Path: `../../hierarchical_random/runs/run_20251104_171159/checkpoints/checkpoint_iter_3658.pt`
- Iterations: 3,658
- Loss: 0.0908
- Convergence: 91.1%

**Spiral Model**:
- Path: `../../hierarchical_spiral/runs/run_20251104_171156/checkpoints/checkpoint_iter_4280.pt`
- Iterations: 4,280
- Loss: 0.5502
- Convergence: 90.1%

## Grokking Methodology

**Curriculum Cycling**:
1. Load converged checkpoint
2. Resume training from iteration N
3. Cycle through curriculum: iterate over iteration_order.json
4. Track cycle number: `cycle = (iteration - checkpoint_iter) // 10000`
5. Repeat for MAX_CYCLES (default: 50)

**Example Timeline**:
- **Cycle 0**: Iterations 3658-13657 (random) or 4280-14279 (spiral)
- **Cycle 1**: Iterations 13658-23657 (random) or 14280-24279 (spiral)
- **Cycle 2**: Iterations 23658-33657 (random) or 24280-34279 (spiral)
- ...
- **Cycle 49**: Final cycle before trip wire

## Data Availability

**Verify database**:
```bash
psql -U bdh_user -d bdh_phase3_pretraining -c "SELECT COUNT(*) FROM phase3_curriculum_levels;"
# Expected: 10,000 rows
```

**Verify iteration order**:
```bash
ls -lh ../../phase3_hierarchical_curriculum/iteration_order.json
# Expected: ~200KB JSON file
```

**Verify checkpoints**:
```bash
ls -lh ../../hierarchical_random/runs/run_20251104_171159/checkpoints/checkpoint_iter_3658.pt
ls -lh ../../hierarchical_spiral/runs/run_20251104_171156/checkpoints/checkpoint_iter_4280.pt
# Expected: ~4.6GB each
```

## Notes

**Data Reuse**: This experiment reuses the exact same curriculum and iteration order as the pre-training experiments. This ensures:
- Direct comparability (same training distribution)
- Reproducibility (fixed seed)
- Efficiency (no new data preparation needed)

**Curriculum Completeness**: Each cycle represents a complete pass through all 10 curriculum levels, ensuring balanced exposure to all topic areas.

**Grokking Detection**: The 5-criteria detector monitors for sudden improvements in loss, convergence, and layer activation patterns that indicate grokking transitions.
