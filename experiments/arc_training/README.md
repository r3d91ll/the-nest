# ARC Training

Training on Abstract Reasoning Corpus to test spatial-abstract reasoning layer specialization.

## Configuration

- **Model**: BDH (6 layers, 256 dim, 4 heads)
- **Dataset**: ARC JSON-serialized (~2.8MB)
- **Training**: 1000 iterations
- **Encoding**: Byte-level (vocab_size=256)

## Key Results

- **Layer 5 Dominant**: Max activation 120.1
- **Progressive Building**: Clean monotonic increase through layers
- **Spatial Reasoning**: Requires full layer hierarchy

## Layer Activation Pattern

```
Layer 0: 67.8
Layer 1: 75.2
Layer 2: 82.4
Layer 3: 94.1
Layer 4: 103.6
Layer 5: 120.1  ← STRONGEST
```

**Interpretation**: Layer 5 dominance indicates deep abstract reasoning. Spatial transformations require building through ALL intermediate layers.
