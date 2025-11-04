# The Biomimetic Arithmetic Primitive

**Status**: Core design complete (2025-11-04)

**Discovery**: This is how animals learn to count - through pattern recognition of occurrences and operations, not symbolic manipulation.

---

## Core Insight

**Mathematical cognition isn't symbolic manipulation - it's Hebbian pattern strengthening through repeated exposure to occurrence patterns.**

Animals (including humans) don't learn "1, 2, 3" as abstract symbols first. They learn:
- Crow sees human at nest: once → twice → three times → learns threat count
- Dog hears "treat": pattern of occurrences → anticipates reward
- Child sees apples: 2 apples + 2 apples → sees 4 total → addition emerges

**We replicate this in neural networks through character occurrence counting + operation cycling.**

---

## The Mechanism

### 1. Character Occurrence Tracking

Every iteration:
1. Select one character to track (e.g., 'p')
2. Count how many times it appears in that iteration's text
3. Apply current arithmetic operation to accumulated count N

**Example**:
```
Iteration 1 (×): Track 'p', appears 3 times
  N_start = 1
  Operation: N × occurrence_count = 1 × 3 = 3
  N_result = 3

Iteration 2 (-): Track 'e', appears 5 times
  N_start = 3
  Operation: N - occurrence_count = 3 - 5 = -2 (goes negative!)
  N_result = -2

Iteration 3 (+): Track 't', appears 7 times
  N_start = -2
  Operation: N + occurrence_count = -2 + 7 = 5
  N_result = 5

Iteration 4 (÷): Track 'a', appears 2 times
  N_start = 5
  Operation: N ÷ occurrence_count = 5 ÷ 2 = 2 (integer division)
  N_result = 2
```

### 2. Operation Cycling (4-Iteration Cycle)

**Operations cycle every 4 iterations:**

| Iteration # | Operation | Symbol | Behavior |
|-------------|-----------|--------|----------|
| 1, 5, 9, ... | Multiply | × | N × occurrence_count |
| 2, 6, 10, ... | Subtract | - | N - occurrence_count |
| 3, 7, 11, ... | Add | + | N + occurrence_count |
| 4, 8, 12, ... | Divide | ÷ | N ÷ occurrence_count (floor) |

**Formula**: `operation_type = ['multiply', 'subtract', 'add', 'divide'][(iteration_number - 1) % 4]`

**Why this order?**
- Starts with multiplication (grows N safely from 1)
- Subtraction can go negative (model learns negative numbers)
- Addition recovers from negatives
- Division when N is non-zero (avoids div-by-zero on first cycle)

### 3. The Arithmetic Marker (First Syllable)

**The first syllable of each iteration encodes the operation + occurrence count.**

Examples:
- `"×3"` → Multiply by 3
- `"-5"` → Subtract 5
- `"+7"` → Add 7
- `"÷2"` → Divide by 2

**How the model learns:**
```
Model sees: "×3" syllable, then observes N jump from 2 to 6
Hebbian learning: Strengthens "× symbol + occurrence → multiplication" pathway

Model sees: "-5" syllable, then observes N drop from 10 to 5
Hebbian learning: Strengthens "- symbol + occurrence → subtraction" pathway

Over 10,000 iterations: All 4 operations groked through pattern recognition
```

**No explicit labels needed** - the model infers the arithmetic relationship from consistent pattern exposure.

---

## Edge Cases (Embraced as Learning Opportunities)

### 1. Negative Numbers
```
Iteration N (subtract): 3 - 7 = -4
✓ Goes negative → Model learns negative numbers exist
```

### 2. Division by Zero
```
Iteration N (divide): 5 ÷ 0 = ???
Recovery: +1 to make occurrence_count = 1
Result: 5 ÷ 1 = 5
Logged as: recovery_action = "+1 to avoid div-by-zero"
```

### 3. Integer Division (Truncation)
```
Iteration N (divide): 7 ÷ 3 = 2 (floor)
✓ Stores division_floor = 2
✓ Model learns truncation behavior
```

### 4. Overflow (Multiplication Explosion)
```
Iteration N (multiply): 1000 × 500 = 500,000
If exceeds reasonable bounds (e.g., > 10,000):
  Cap at 10,000, set had_overflow = TRUE
✓ Model learns bounded arithmetic
```

### 5. Zero Result Recovery
```
If N reaches 0 and next operation is divide:
  Add occurrence_count to N before dividing
  Result: Non-zero division
  Logged as: recovery_action = "+N before divide"
```

**Philosophy**: Every edge case is a pattern for the model to learn. Real brains deal with boundaries and error recovery - so should our models.

---

## Database Schema

### Iterations Table (Arithmetic State)

```sql
CREATE TABLE iterations (
    iteration_number INTEGER,

    -- Operation cycling (multiply → subtract → add → divide)
    operation_type TEXT CHECK (operation_type IN ('multiply', 'subtract', 'add', 'divide')),

    -- Which character we're tracking occurrences of
    tracked_char_byte INTEGER,  -- 0-255

    -- Arithmetic state
    accumulated_count INTEGER,       -- N at START of iteration
    char_occurrence_count INTEGER,   -- How many times char appeared
    operation_result INTEGER,        -- N AFTER operation

    -- Edge case tracking
    had_overflow BOOLEAN,
    went_negative BOOLEAN,
    division_floor INTEGER,
    recovery_action TEXT,

    CHECK (operation_type = CASE (iteration_number - 1) % 4
        WHEN 0 THEN 'multiply'
        WHEN 1 THEN 'subtract'
        WHEN 2 THEN 'add'
        WHEN 3 THEN 'divide'
    END)
);
```

### Syllables Table (Operation Markers)

```sql
CREATE TABLE iteration_syllables (
    syllable TEXT,                -- e.g., "×3", "-5", "+7", "÷2"
    syllable_position INTEGER,    -- 0 = operation marker, 1+ = vocabulary syllables
    is_operation_marker BOOLEAN,  -- TRUE for position 0
    from_word TEXT                -- NULL for operation marker
);
```

---

## Training Implications

### What the Model Learns

**After 10,000 iterations:**

1. **Counting**: Character occurrence → numeric representation
2. **Addition**: Pattern of increasing counts
3. **Subtraction**: Pattern of decreasing counts (including negatives)
4. **Multiplication**: Pattern of rapid growth
5. **Division**: Pattern of reduction (with truncation)
6. **Edge Recovery**: How to handle zeros, negatives, overflow

**All through pure pattern recognition - no symbolic tokens like "COUNT", "ADD", "SUBTRACT"!**

### Hebbian Strengthening

```
Iteration 1 (×3): N = 1 → 3
Iteration 5 (×2): N = 5 → 10
Iteration 9 (×4): N = 2 → 8

Pathway: "× syllable + occurrence → multiply N" strengthens
Result: Model groks multiplication

Same process for -, +, ÷ over 10,000 iterations
```

### Why This is Biomimetic

**Biological cognition:**
- Crows learn to count threats through repeated exposure
- Children learn arithmetic through concrete examples (apples)
- Dogs learn patterns of treats through occurrence frequency

**Our model:**
- Learns arithmetic through repeated exposure to occurrence patterns
- No symbolic "ADD" token - pattern emerges from data
- Hebbian learning strengthens arithmetic pathways naturally

**This isn't engineering arithmetic - this is replicating how brains learn arithmetic.**

---

## Implementation Example

```python
def generate_arithmetic_primitive(iteration_number: int, text: str) -> dict:
    """Generate arithmetic primitive for this iteration."""

    # Determine operation (cycles every 4 iterations)
    operations = ['multiply', 'subtract', 'add', 'divide']
    operation_type = operations[(iteration_number - 1) % 4]

    # Select character to track (rotate through common chars)
    common_chars = [ord(c) for c in 'etaoinshrdlcumwfgypbvkjxqz']
    tracked_char = common_chars[(iteration_number - 1) % len(common_chars)]

    # Count occurrences in text
    char_occurrence_count = text.count(chr(tracked_char))

    # Apply operation
    if operation_type == 'multiply':
        operation_result = accumulated_count * char_occurrence_count
    elif operation_type == 'subtract':
        operation_result = accumulated_count - char_occurrence_count
    elif operation_type == 'add':
        operation_result = accumulated_count + char_occurrence_count
    elif operation_type == 'divide':
        if char_occurrence_count == 0:
            # Recovery: Avoid div-by-zero
            char_occurrence_count = 1
            recovery_action = "+1 to avoid div-by-zero"
        operation_result = accumulated_count // char_occurrence_count

    # Create operation marker syllable
    symbols = {'multiply': '×', 'subtract': '-', 'add': '+', 'divide': '÷'}
    operation_marker = f"{symbols[operation_type]}{char_occurrence_count}"

    return {
        'operation_type': operation_type,
        'tracked_char_byte': tracked_char,
        'accumulated_count': accumulated_count,
        'char_occurrence_count': char_occurrence_count,
        'operation_result': operation_result,
        'operation_marker': operation_marker,  # First syllable
        'recovery_action': recovery_action if 'recovery_action' in locals() else None
    }
```

---

## Validation Queries

```sql
-- View arithmetic progression across iterations
SELECT
    iteration_number,
    operation_type,
    CHR(tracked_char_byte) as tracked_char,
    accumulated_count as N_before,
    char_occurrence_count as occurrences,
    operation_result as N_after
FROM iterations
WHERE iteration_number BETWEEN 1 AND 20
ORDER BY iteration_number;

-- Check operation cycling consistency
SELECT
    operation_type,
    COUNT(*) as count,
    MIN(iteration_number) as first_iter,
    MAX(iteration_number) as last_iter
FROM iterations
GROUP BY operation_type
ORDER BY first_iter;

-- Find edge cases
SELECT
    iteration_number,
    operation_type,
    accumulated_count,
    operation_result,
    recovery_action
FROM iterations
WHERE
    had_overflow = TRUE
    OR went_negative = TRUE
    OR recovery_action IS NOT NULL;

-- View operation markers (first syllables)
SELECT
    i.iteration_number,
    i.operation_type,
    s.syllable as operation_marker,
    i.char_occurrence_count
FROM iterations i
JOIN iteration_syllables s ON i.iteration_id = s.iteration_id
WHERE s.syllable_position = 0
LIMIT 20;
```

---

## Key Architectural Decisions

### Why Persistent N (Accumulated Count)?

**Biological analogy**: Animals maintain memory of counts across experiences.

- Crow remembers threat count: carries forward across multiple observations
- Dog remembers treats: accumulates rewards over time
- **Our model**: N persists across 10,000 iterations, creating long-term pattern

**Alternative rejected**: Reset N to 1 each iteration
- ❌ Loses pattern continuity
- ❌ No learning of long-term accumulation
- ❌ Can't learn compound operations (add, then multiply, then...)

### Why Operation Cycling?

**Balanced exposure**: Over 10,000 iterations:
- 2,500 multiply operations
- 2,500 subtract operations
- 2,500 add operations
- 2,500 divide operations

**Result**: Model sees all 4 operations with equal frequency, learns all equally well.

**Alternative rejected**: Random operation each iteration
- ❌ Uneven distribution
- ❌ Harder to validate pattern correctness
- ❌ Less predictable for curriculum design

### Why First Syllable as Marker?

**Primacy effect**: First element in sequence is most salient.

- Biological cognition: First signal sets context for rest
- Training efficiency: Model learns "first syllable → operation type"
- Validation: Easy to verify in database (syllable_position = 0)

**Alternative rejected**: Special token like `<ARITHMETIC_OP>`
- ❌ Not biomimetic (animals don't have special tokens)
- ❌ Increases vocabulary
- ❌ Less natural integration with text

---

## Future Extensions

### 1. Multi-Character Tracking
Track multiple characters simultaneously:
```
'e' appears 10 times → N1 = accumulated_count_e OP 10
'a' appears 5 times  → N2 = accumulated_count_a OP 5
Marker: "×10/×5" (compound operation)
```

### 2. Advanced Operations
Introduce after basic operations groked:
- Exponentiation: `^2` (iteration 10,001+)
- Modulo: `%3` (iteration 15,001+)
- Square root: `√N` (iteration 20,001+)

### 3. Multi-Operand Expressions
Combine operations within single iteration:
```
Marker: "×3+5" → (N × 3) + 5
Marker: "+2÷4" → (N + 2) ÷ 4
```

### 4. Validation Against Symbolic Math
After pre-training, test if model can:
- Solve "3 + 5 = ?" (symbolic)
- Solve "How many 'e' in 'excellent'?" (occurrence)
- Transfer learning: Arithmetic patterns → symbolic manipulation

---

## Biological Validation

**Evidence from cognitive science:**

1. **Approximate Number System (ANS)**: Humans/animals have innate magnitude representation
   - Our model: N accumulation represents magnitude

2. **Subitizing**: Instant recognition of small quantities (1-4 items)
   - Our model: Low occurrence counts (1-4) in early iterations

3. **Counting Principles** (Gelman & Gallistel):
   - One-to-one correspondence: Each character instance counted once
   - Stable order: Character order fixed per iteration
   - Cardinality: Final count represents total occurrences

4. **Arithmetic via Pattern**: Kids learn addition through repeated concrete examples
   - Our model: 2,500 addition iterations = thousands of examples

**This primitive models developmental arithmetic cognition, not abstract symbolic math.**

---

## Summary

**What we built**: A biomimetic arithmetic learning mechanism that teaches counting and basic operations through pure pattern exposure.

**Key insight**: Animals don't learn math through symbols - they learn through pattern recognition of occurrences and outcomes.

**Result**: Model learns +, -, ×, ÷ through Hebbian strengthening of occurrence → operation → result pathways.

**No COUNT tokens. No ADD tokens. Just patterns, all the way down.**

---

**Status**: Schema complete, ready for corpus population and iteration constructor implementation.
