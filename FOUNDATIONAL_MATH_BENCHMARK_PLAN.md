# Foundational Math Benchmark Plan

**Date**: 2025-10-31
**Purpose**: Test if Layer 0 activation represents foundational mathematical primitives, not "simplicity"

---

## Hypothesis Revision

### Original Interpretation (WRONG)
```
Layer 0 dominance (GSM8K) = SIMPLE task (pattern matching)
Layer 5 dominance (ARC) = COMPLEX task (deep reasoning)
```

### New Interpretation (TESTABLE)
```
Layer 0 = FOUNDATIONAL MATH PRIMITIVES (numbers, arithmetic, counting)
Layer 5 = SPATIAL/RELATIONAL ABSTRACTIONS (built on Layer 0 primitives)
```

**Key Insight**: GSM8K and ARC may require the SAME abstraction depth, just at different levels:
- GSM8K directly uses math primitives → Layer 0 activates
- ARC builds spatial reasoning ON TOP OF math primitives → Layer 5 activates (but Layer 0 still provides foundation)

---

## Proposed Benchmark Categories

### Category 1: Pure Arithmetic (Predict: Layer 0 dominant)

**Hypothesis**: Direct arithmetic operations activate Layer 0 (foundational).

**Datasets to create**:

#### 1A: Simple Arithmetic Expressions
```
Format: "<operand1> <op> <operand2> = <result>"
Examples:
  5 + 3 = 8
  12 - 7 = 5
  6 * 4 = 24
  20 / 5 = 4

Size: 10,000 expressions
Operations: +, -, *, /
Range: 0-100
File: arithmetic_simple.txt (~200 KB)
```

**Test**: Does this activate Layer 0 even more strongly than GSM8K?

---

#### 1B: Multi-Step Arithmetic
```
Format: "(<expr1>) <op> (<expr2>) = <result>"
Examples:
  (5 + 3) * 2 = 16
  (12 - 7) + (6 * 4) = 29
  ((10 + 5) * 2) - 3 = 27

Size: 10,000 expressions
Depth: 2-3 nested operations
Range: 0-100
File: arithmetic_nested.txt (~300 KB)
```

**Test**: Does nesting shift activation to Layer 1-2, or stay at Layer 0?

---

#### 1C: Arithmetic Sequences
```
Format: "Sequence: <n1>, <n2>, <n3>, <n4>, <n5>\nNext: <n6>"
Examples:
  Sequence: 2, 4, 6, 8, 10
  Next: 12

  Sequence: 1, 3, 9, 27, 81
  Next: 243

Size: 5,000 sequences
Types: Arithmetic progressions, geometric progressions
File: arithmetic_sequences.txt (~150 KB)
```

**Test**: Pattern recognition - Layer 0 (primitives) or Layer 2-3 (abstraction)?

---

### Category 2: Counting and Cardinality (Predict: Layer 0 dominant)

**Hypothesis**: Counting is a fundamental primitive, activates Layer 0.

#### 2A: Object Counting
```
Format: "Objects: <symbol repeated N times>\nCount: <N>"
Examples:
  Objects: * * * * *
  Count: 5

  Objects: # # # # # # # #
  Count: 8

Size: 10,000 counting problems
Range: 1-50 objects
Symbols: *, #, @, +, o
File: counting_objects.txt (~200 KB)
```

**Test**: Visual counting → Layer 0 (primitives) or Layer 1 (pattern)?

---

#### 2B: Number Sequences (Counting)
```
Format: "Start: <n1>\nEnd: <n2>\nCount: <n2-n1+1>"
Examples:
  Start: 5
  End: 12
  Count: 8

Size: 10,000 problems
Range: 0-100
File: counting_ranges.txt (~150 KB)
```

---

### Category 3: Number Comparison (Predict: Layer 0 dominant)

**Hypothesis**: Comparison operations are primitive, activate Layer 0.

#### 3A: Simple Comparisons
```
Format: "<n1> <op> <n2> = <result>"
Examples:
  5 > 3 = True
  12 < 7 = False
  8 == 8 = True
  15 != 15 = False

Size: 10,000 comparisons
Operations: >, <, ==, !=, >=, <=
Range: 0-100
File: comparisons.txt (~150 KB)
```

---

#### 3B: Multi-Number Comparisons
```
Format: "Largest: <n1>, <n2>, <n3>\nAnswer: <max>"
Examples:
  Largest: 5, 12, 3
  Answer: 12

  Smallest: 23, 7, 15
  Answer: 7

Size: 10,000 problems
Count: 3-5 numbers
Range: 0-100
File: comparisons_multi.txt (~200 KB)
```

---

### Category 4: Basic Geometry (Predict: Layer 1-2)

**Hypothesis**: Spatial primitives activate slightly deeper than arithmetic.

#### 4A: Grid Counting
```
Format: "Grid:\n<NxM grid of symbols>\nCount: <total>"
Examples:
  Grid:
  * * *
  * * *
  Count: 6

Size: 5,000 grids
Dimensions: 2x2 to 5x5
File: grid_counting.txt (~500 KB)
```

**Test**: Spatial counting - Layer 0 (counting) or Layer 2 (spatial)?

---

#### 4B: Simple Shapes
```
Format: "Shape: <dimensions>\nArea: <area>\nPerimeter: <perimeter>"
Examples:
  Shape: Rectangle 5x3
  Area: 15
  Perimeter: 16

Size: 5,000 shapes
Types: Rectangle, square, triangle
Range: 1-20 dimensions
File: shapes_basic.txt (~200 KB)
```

**Test**: Geometric reasoning - Layer 1-2 (formulas) or Layer 0 (arithmetic)?

---

### Category 5: Number Theory Basics (Predict: Layer 1-2)

**Hypothesis**: Slightly more abstract than arithmetic, but still fundamental.

#### 5A: Even/Odd Classification
```
Format: "Number: <n>\nType: <Even|Odd>"
Examples:
  Number: 7
  Type: Odd

  Number: 24
  Type: Even

Size: 10,000 problems
Range: 0-1000
File: even_odd.txt (~150 KB)
```

---

#### 5B: Prime Numbers
```
Format: "Number: <n>\nPrime: <Yes|No>"
Examples:
  Number: 17
  Prime: Yes

  Number: 24
  Prime: No

Size: 5,000 problems
Range: 2-100
File: primes.txt (~100 KB)
```

**Test**: Prime detection - Layer 1 (simple rule) or Layer 2-3 (trial division)?

---

### Category 6: Digit Operations (Predict: Layer 0-1)

**Hypothesis**: Digit-level operations are fundamental to byte-level encoding.

#### 6A: Digit Sum
```
Format: "Number: <n>\nDigit Sum: <sum_of_digits>"
Examples:
  Number: 123
  Digit Sum: 6

  Number: 4567
  Digit Sum: 22

Size: 10,000 problems
Range: 0-9999
File: digit_sum.txt (~150 KB)
```

**Test**: Does byte-level model learn digit extraction at Layer 0?

---

#### 6B: Digit Counting
```
Format: "Number: <n>\nDigits: <count>"
Examples:
  Number: 1234
  Digits: 4

  Number: 56
  Digits: 2

Size: 10,000 problems
Range: 0-999999
File: digit_count.txt (~150 KB)
```

---

## Experimental Protocol

### Training Configuration (Same as GSM8K/ARC)
```python
BDH_CONFIG = BDHConfig(
    n_layer=6,
    n_embd=256,
    dropout=0.1,
    n_head=4,
    mlp_internal_dim_multiplier=128,
    vocab_size=256
)

BLOCK_SIZE = 256
BATCH_SIZE = 32
MAX_ITERS = 1000
LEARNING_RATE = 1e-3
```

### Analysis Pipeline

For each benchmark:
1. Generate dataset (10,000 examples)
2. Train BDH model (1000 iterations)
3. Run full layer analysis (all 6 layers)
4. Record dominant layer and activation profile
5. Compare to GSM8K, ARC, Shakespeare patterns

---

## Predictions

### If Layer 0 = Foundational Math Primitives

| Benchmark | Expected Dominant Layer | Reasoning |
|-----------|------------------------|-----------|
| Simple Arithmetic | **Layer 0** | Direct primitive operations |
| Nested Arithmetic | **Layer 1** | Requires parsing nesting |
| Counting Objects | **Layer 0** | Fundamental counting |
| Comparisons | **Layer 0** | Primitive operations |
| Arithmetic Sequences | **Layer 2** | Pattern abstraction |
| Grid Counting | **Layer 1-2** | Spatial + counting |
| Even/Odd | **Layer 1** | Simple modulo rule |
| Primes | **Layer 2** | More complex rule |
| Digit Sum | **Layer 0-1** | Byte-level digit extraction |

### Critical Tests

**Test 1: Simple Arithmetic vs GSM8K**
- If Arithmetic activates Layer 0 MORE strongly than GSM8K → GSM8K uses primitives + additional processing
- If similar activation → GSM8K IS just arithmetic

**Test 2: Counting vs ARC**
- If Counting activates Layer 0, ARC activates Layer 5 → ARC builds on counting primitives
- Can we see Layer 0 activation in ARC model too? (Check historical data)

**Test 3: Nested Arithmetic Layer Shift**
- If (5+3) stays Layer 0, but ((5+3)*2) shifts to Layer 1 → Depth matters
- If all stay Layer 0 → Layer 0 handles complex expressions

---

## Implementation Plan

### Phase 1: Dataset Generation (Day 1)

Create data generation scripts for all 12 benchmarks:

```bash
cd /home/todd/olympus/models/BDH/training-datasets/math-primitives
mkdir -p arithmetic counting comparisons geometry number-theory digits

# Generate all datasets
python generate_arithmetic_simple.py
python generate_arithmetic_nested.py
python generate_arithmetic_sequences.py
python generate_counting_objects.py
python generate_counting_ranges.py
python generate_comparisons.py
python generate_comparisons_multi.py
python generate_grid_counting.py
python generate_shapes_basic.py
python generate_even_odd.py
python generate_primes.py
python generate_digit_sum.py
python generate_digit_count.py
```

### Phase 2: Batch Training (Days 2-3)

Train models in parallel (using separate GPUs or sequentially):

```bash
# Create training scripts for each benchmark
for benchmark in arithmetic_simple arithmetic_nested counting_objects comparisons; do
    python train_math_primitive.py --dataset $benchmark --output results_$benchmark
done

# Each training run: ~25 minutes (1000 iterations)
# Total: ~5 hours for all 12 benchmarks (sequential)
# Or: ~30 minutes if 12 GPUs parallel
```

### Phase 3: Analysis (Day 4)

Run layer analysis for all models:

```bash
# Analyze all benchmarks
for benchmark in results_*/; do
    python analyze_math_primitive_layers.py --results-dir $benchmark
done

# Create comparison report
python compare_all_math_primitives.py --output MATH_PRIMITIVES_COMPARISON.md
```

### Phase 4: Interpretation (Day 5)

**Questions to answer**:
1. Does simple arithmetic activate Layer 0 more than GSM8K?
2. Do all "primitive" benchmarks cluster at Layer 0?
3. Does nesting/complexity shift activation deeper?
4. Can we predict layer activation from task properties?

---

## Expected Outcomes

### Outcome A: Layer 0 = Arithmetic Primitives (Hypothesis Confirmed)

**Pattern**:
- Simple Arithmetic: Layer 0 (max ~100+)
- Counting: Layer 0 (max ~90-100)
- Comparisons: Layer 0 (max ~90-100)
- GSM8K: Layer 0 (max ~89) - Uses primitives + word parsing
- ARC: Layer 5 (max ~120) - Uses primitives + spatial abstractions

**Interpretation**:
- Layer 0 learns fundamental math operations (byte-level number recognition + arithmetic)
- GSM8K activates Layer 0 because it DIRECTLY uses these primitives
- ARC activates Layer 5 because it builds complex spatial reasoning ON TOP of primitives

**Implication**: Both tasks require mathematical foundation, but:
- GSM8K: Math IS the task (Layer 0 sufficient)
- ARC: Math is the SUBSTRATE for spatial reasoning (Layer 5 builds on Layer 0)

---

### Outcome B: Layer 0 = Byte-Level Patterns (Hypothesis Rejected)

**Pattern**:
- Simple Arithmetic: Layer 1-2 (not Layer 0)
- Only GSM8K format markers activate Layer 0
- Math operations happen in Layer 1+

**Interpretation**:
- Layer 0 only detects surface-level byte patterns (===, digits)
- Actual mathematical reasoning happens in deeper layers
- GSM8K's Layer 0 dominance IS about format markers, not math

**Implication**: Original interpretation was correct - GSM8K shows shallow pattern matching.

---

### Outcome C: Hierarchical Dependency (New Discovery)

**Pattern**:
- Simple Arithmetic: Layer 0
- Nested Arithmetic: Layer 1
- Sequences: Layer 2
- GSM8K: All layers active (0-2) simultaneously

**Interpretation**:
- Math reasoning requires MULTIPLE layers working together
- Layer 0: Digit recognition
- Layer 1: Operation execution
- Layer 2: Multi-step chains
- GSM8K shows "distributed" math processing

**Implication**: Our analysis method (max activation) misses distributed patterns.

---

## Validation Against Existing Data

### Re-examine ARC Model

**Question**: Does ARC model ALSO show Layer 0 activation (just not dominant)?

**Method**:
```python
# Load ARC model
checkpoint = torch.load("results_arc/final_model.pt")
model = InstrumentedBDH(BDH_CONFIG).to(device)
model.load_state_dict(checkpoint['model_state_dict'])

# Analyze ALL layers (not just max)
for layer_idx in range(6):
    print(f"Layer {layer_idx}: max={...}, mean={...}, p99={...}")
```

**Hypothesis**: ARC model should show:
- Layer 0: ~70-80 (counting/arithmetic primitives)
- Layer 5: ~120 (spatial abstractions)

If true → Both layers active, just Layer 5 MORE active.

---

### Re-examine GSM8K Model

**Question**: Do Layers 1-5 show ANY differentiation (not just uniform ~78)?

**Method**: Look at per-neuron activation patterns, not just layer averages.

**Hypothesis**: Layers 1-5 might have:
- Layer 1: Word boundary detection
- Layer 2: Number extraction from text
- Layer 3: Problem structure parsing
- Layer 4-5: Reasoning chains

If true → Layers ARE differentiating, just max activation obscures it.

---

## Alternative Analysis Methods

### Method 1: Cumulative Activation

Instead of "max activation per layer," measure "total activation contribution":

```python
layer_contribution = []
for layer_idx, xy_sparse in enumerate(model.internals['xy_sparse']):
    total_activation = xy_sparse.sum()
    layer_contribution.append(total_activation)

# Shows which layers contribute MOST to overall processing
```

---

### Method 2: Functional Ablation

Test if Layer 0 is NECESSARY for GSM8K:

```python
# Zero out Layer 0 activations
model.layers[0].zero_output = True

# Evaluate performance
loss_with_L0, loss_without_L0 = evaluate_model()

# If loss_without_L0 >> loss_with_L0 → Layer 0 is critical
# If similar → Layer 0 is not necessary (other layers compensate)
```

---

### Method 3: Cross-Dataset Transfer

**Experiment**:
1. Train model on Simple Arithmetic (Layer 0 dominant)
2. Transfer to GSM8K (fine-tune)
3. Check if transfer is positive

**If positive transfer** → GSM8K uses same Layer 0 primitives
**If negative transfer** → GSM8K is different task

---

## Timeline

### Immediate Next Steps (This Week)

**Day 1** (Today):
- Create dataset generation scripts (all 12 benchmarks)
- Generate first 3 datasets: Simple Arithmetic, Counting Objects, Comparisons
- Start training on Simple Arithmetic

**Day 2**:
- Complete all dataset generation
- Train 6 benchmarks (half the suite)
- Run initial analysis

**Day 3**:
- Train remaining 6 benchmarks
- Complete all layer analyses
- Begin comparison report

**Day 4**:
- Cross-dataset comparison
- Re-analyze ARC and GSM8K with new insights
- Draft interpretation document

**Day 5**:
- Functional ablation tests
- Transfer learning experiments
- Final report and recommendations

---

## Success Criteria

### Hypothesis Confirmed (Layer 0 = Math Primitives)

**Evidence**:
- ✅ Simple Arithmetic activates Layer 0 (max > 95)
- ✅ Counting activates Layer 0 (max > 90)
- ✅ Comparisons activate Layer 0 (max > 90)
- ✅ Nested operations shift to Layer 1-2
- ✅ Transfer from Arithmetic → GSM8K is positive

**Conclusion**: Layer 0 learns fundamental mathematical primitives. GSM8K and ARC both use these, but at different abstraction levels.

---

### Hypothesis Rejected (Layer 0 = Format Markers)

**Evidence**:
- ❌ Simple Arithmetic activates Layer 1-2 (NOT Layer 0)
- ❌ Only structured formats activate Layer 0
- ❌ Math reasoning happens in deeper layers
- ❌ No transfer from Arithmetic → GSM8K

**Conclusion**: Original interpretation correct - Layer 0 detects format markers, not mathematical concepts.

---

### Alternative Discovery

**Evidence**:
- ⚡ Multiple layers show comparable activation
- ⚡ Distributed processing across layers
- ⚡ Max activation metric misleading

**Conclusion**: Need new analysis methods to understand multi-layer processing.

---

## Files to Create

### Data Generation Scripts
- `generate_arithmetic_simple.py`
- `generate_arithmetic_nested.py`
- `generate_arithmetic_sequences.py`
- `generate_counting_objects.py`
- `generate_counting_ranges.py`
- `generate_comparisons.py`
- `generate_comparisons_multi.py`
- `generate_grid_counting.py`
- `generate_shapes_basic.py`
- `generate_even_odd.py`
- `generate_primes.py`
- `generate_digit_sum.py`
- `generate_digit_count.py`

### Training Scripts
- `train_math_primitive.py` (universal script with --dataset flag)

### Analysis Scripts
- `analyze_math_primitive_layers.py` (reuse existing layer analysis)
- `compare_all_math_primitives.py` (new comparison script)

### Documentation
- `MATH_PRIMITIVES_RESULTS.md` (results report)
- `LAYER_0_INTERPRETATION.md` (final interpretation)

---

## Budget Estimate

### Computational Cost
- 12 benchmarks × 1000 iterations × ~25 minutes = ~5 hours GPU time
- Plus analysis: +2 hours
- **Total: ~7 hours GPU time** (single RTX 3090 or similar)

### Storage
- 12 datasets × ~200 KB average = ~2.4 MB
- 12 model checkpoints × ~100 MB = ~1.2 GB
- Analysis results: ~50 MB
- **Total: ~1.3 GB**

### Human Time
- Dataset generation: 4 hours (scripting)
- Training monitoring: 2 hours (can run overnight)
- Analysis: 4 hours
- Interpretation: 6 hours
- **Total: ~16 hours (2 days)**

---

## Conclusion

This benchmark suite will definitively test whether Layer 0 activation in GSM8K represents:

**A)** Foundational mathematical primitives (numbers, arithmetic) → VALIDATED by simple arithmetic tests
**B)** Shallow format pattern matching (===, markers) → REJECTED if arithmetic also shows Layer 0
**C)** Byte-level number encoding → TESTED by digit operations

**Critical Insight**: If simple arithmetic ALSO activates Layer 0 strongly, then GSM8K's Layer 0 dominance is NOT about "simplicity" but about DIRECT USE of mathematical primitives. ARC's Layer 5 dominance would then mean it BUILDS spatial abstractions ON TOP of these primitives, requiring deeper layers to combine math + spatial reasoning.

This reframes the entire hypothesis from:
- ❌ "Task complexity → Layer depth"

To:
- ✅ "Abstraction foundation → Layer 0, Composite abstractions → Deeper layers"

---

**Next Step**: Create first dataset generation script and start training.
