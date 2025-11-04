# Phase 1 Revised - Dataset Sources

**Note**: This experiment uses the SAME datasets as Phase 2 Grokking Study.

All datasets are symlinked from the main `training-datasets/` directory.

## Curriculum Levels

### Level 0-1: Basic Arithmetic
**Source**: `/home/todd/olympus/models/BDH/training-datasets/arithmetic/`
- `level0.jsonl`: Addition and subtraction (10,000 problems)
- `level1.jsonl`: Multiplication and division (10,000 problems)

### Level 2-3: Cross-Modal Pattern Recognition (ARC Puzzles)
**Source**: `/home/todd/olympus/models/BDH/training-datasets/arc_puzzles/`
- `training/`: 400 training puzzles
- `evaluation/`: 400 evaluation puzzles
- **Format**: Grid transformations with input/output examples

### Level 4: Symbolic Reasoning (OS Commands)
**Source**: `/home/todd/olympus/models/BDH/training-datasets/os_commands/`
- Synthetic dataset of shell commands with descriptions
- Format: Natural language → command mapping

### Level 5: Code Comprehension (Python Examples)
**Source**: `/home/todd/olympus/models/BDH/training-datasets/python_code_examples.jsonl`
- Python code snippets with comments
- Demonstrates code structure and logic

## Curriculum Weights

**Uniform sampling** throughout training:
```python
[0.17, 0.17, 0.17, 0.17, 0.16, 0.16]
```

All levels sampled equally - no progression, no shifting weights.

## Total Dataset Size

- **Training examples**: ~45,000 across all levels
- **Validation split**: 10% held out
- **Test split**: Separate evaluation benchmarks (ARC, GSM8K, MATH)

## Setup

Datasets are already created and symlinked. No additional setup required.

See Phase 2 documentation for detailed dataset creation process.
