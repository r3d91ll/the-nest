# GSM8K Training

Training on Grade School Math word problems to test mathematical reasoning layer specialization.

## Configuration

- **Model**: BDH (6 layers, 256 dim, 4 heads)
- **Dataset**: GSM8K (7,473 problems, ~4.4MB)
- **Training**: 1000 iterations
- **Encoding**: Byte-level (vocab_size=256)

## Key Results

- **Layer 0 Dominant**: Max activation 89.3 (UNEXPECTED!)
- **Flat Profile**: Layers 1-5 uniform (~78)
- **Hypothesis Rejected**: Predicted Layer 3-4, observed Layer 0

## Layer Activation Pattern

```
Layer 0: 89.3  ← STRONGEST (unexpected!)
Layer 1: 77.4
Layer 2: 77.8
Layer 3: 78.9  ← PREDICTED HERE
Layer 4: 78.9  ← OR HERE
Layer 5: 78.2
```

**Interpretation**: Layer 0 dominance suggests either:
1. Mathematical primitives (foundational operations)
2. Format pattern matching (=== markers)
3. Shallow encoding limitation

**Next Steps**: Test with pure arithmetic benchmarks to validate foundational math hypothesis.
