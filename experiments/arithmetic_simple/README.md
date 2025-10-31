# Arithmetic Simple Training

Training on pure arithmetic expressions to test the Foundational Math Primitives hypothesis.

## Configuration

- **Model**: BDH (6 layers, 256 dim, 4 heads)
- **Dataset**: Simple arithmetic (10,000 expressions, ~128 KB)
- **Training**: 1000 iterations
- **Encoding**: Byte-level (vocab_size=256)

## Hypothesis

**Foundational Math Primitives**: Layer 0 represents fundamental mathematical operations (numbers, arithmetic, counting)

**Prediction**:
- Layer 0 dominant with max activation > 95
- If Arithmetic > GSM8K → Pure arithmetic is MORE fundamental
- If Arithmetic ≈ GSM8K → GSM8K IS essentially pure arithmetic

## Dataset Format

```
Format: <operand1> <op> <operand2> = <result>

Examples:
  61 / 38 = 1
  85 - 35 = 50
  60 * 81 = 4860
  27 + 11 = 38

Operations: +, -, *, / (equally distributed)
Range: 0-100
Size: 10,000 expressions
```

## Running the Experiment

```bash
# 1. Generate dataset (already done)
python src/data_prep/generate_arithmetic_simple.py

# 2. Train model (~25 minutes on GPU)
python experiments/arithmetic_simple/code/train_arithmetic.py

# 3. Analyze layer patterns
python experiments/arithmetic_simple/code/analyze_arithmetic_layers.py
```

## Expected Results

### If Hypothesis Confirmed (Layer 0 = Math Primitives)

**Pattern**:
- Layer 0: max > 95 (STRONGEST)
- Layers 1-5: significantly lower

**Interpretation**:
- Layer 0 learns foundational mathematical operations
- Pure arithmetic directly activates these primitives
- GSM8K's Layer 0 dominance (89.3) explained: uses same primitives + word parsing

### If Hypothesis Rejected (Layer 0 = Format Markers)

**Pattern**:
- Layer 1-2 dominant (NOT Layer 0)
- Layer 0 only detects format patterns

**Interpretation**:
- Layer 0 detects byte-level patterns, not math concepts
- Actual arithmetic happens in deeper layers
- GSM8K's Layer 0 dominance is coincidental

## Comparison Targets

| Dataset | Expected Layer | Reasoning |
|---------|---------------|-----------|
| **Arithmetic** | **Layer 0** | Direct primitive operations |
| **GSM8K** | Layer 0 | Uses primitives + word problems |
| **Shakespeare** | Layer 1 | Syntactic structure |
| **ARC** | Layer 5 | Spatial abstractions built on primitives |

## Files

- `code/train_arithmetic.py` - Training script
- `code/analyze_arithmetic_layers.py` - Layer analysis
- `models/` - Model checkpoints (gitignored)
- `results/` - Training outputs (gitignored)
- `arithmetic_layer_analysis.json` - Analysis results
- `arithmetic_layer_analysis.png` - Visualization

## Status

- ✅ Dataset generated (10,000 expressions, 128 KB)
- ✅ Training script created
- ✅ Analysis script created
- ⏳ Training pending
- ⏳ Analysis pending
- ⏳ Hypothesis validation pending
