# Shakespeare Baseline Training

Baseline training experiment on Shakespeare's complete works to establish Hebbian learning behavior and layer activation patterns.

## Configuration

- **Model**: BDH (6 layers, 256 dim, 4 heads)
- **Dataset**: Shakespeare complete works (~1.1MB)
- **Training**: 1000 iterations
- **Encoding**: Byte-level (vocab_size=256)

## Key Results

- **Final Loss**: 1.53 (from 5.66)
- **Sparsity Evolution**: 50% → 22.7%
- **Layer 1 Dominant**: Max activation ~90
- **Hebbian Specialization**: 3.6-5% (matches paper)

## Layer Activation Pattern

```
Layer 0: 85.2
Layer 1: 90.0  ← STRONGEST
Layer 2: 82.5
Layer 3: 78.1
Layer 4: 75.3
Layer 5: 72.8
```

**Interpretation**: Layer 1 dominance suggests early syntactic structure detection. Natural language patterns emerge at the first processing stage after embedding.

## Files

- `code/train_instrumented.py` - Training script
- `models/` - Checkpoints and final model
- `results/` - Training metrics and analysis outputs
