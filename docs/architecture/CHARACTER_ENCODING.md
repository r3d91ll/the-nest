# Character Encoding Architecture

**Created**: 2025-11-04
**Status**: Active - Implemented in Phase3Dataset

---

## Overview

BDH uses a **fixed vocabulary tokenizer** with **sequential token IDs**, NOT arbitrary UTF-8 byte codes.

This architectural decision ensures the model learns meaningful character relationships through structured token embeddings.

---

## The Problem with UTF-8 Encoding

**Before** (UTF-8 bytes):
```python
text = "ABC"
bytes = text.encode('utf-8')  # [65, 66, 67]
# A=65, B=66, C=67 (arbitrary ASCII codes)
```

**Issues**:
1. **Arbitrary mapping**: 'A'=65, 'a'=97 are far apart in embedding space
2. **No semantic structure**: Uppercase/lowercase/digits scattered randomly
3. **Wasted capacity**: Model must learn "byte 65 means uppercase A"
4. **Inconsistent distances**: 'A' to 'B' distance ≠ 'a' to 'b' distance

---

## The Solution: Fixed Vocabulary Order

**After** (CharTokenizer with sequential IDs):
```python
from src.data import CharTokenizer

tokenizer = CharTokenizer()
tokens = tokenizer.encode("ABC")  # [3, 4, 5]
# A=3, B=4, C=5 (sequential in fixed order)
```

**Benefits**:
1. **Sequential mapping**: Characters in same category are adjacent
2. **Semantic structure**: Uppercase grouped, lowercase grouped, digits grouped
3. **Efficient learning**: Model sees structured relationships immediately
4. **Consistent distances**: Adjacent letters = adjacent tokens

---

## Vocabulary Structure

The vocabulary is **ALWAYS** presented in the same order (like singing the alphabet song):

```
Token Range    Category                Example
-----------    --------                -------
0-2            Special tokens          <PAD>=0, <UNK>=1, <EOS>=2
3-28           Uppercase letters       A=3, B=4, C=5, ..., Z=28
29-54          Lowercase letters       a=29, b=30, c=31, ..., z=54
55-64          Digits                  0=55, 1=56, 2=57, ..., 9=64
65-68          Whitespace              space=65, \n=66, \t=67, \r=68
69-100         Common punctuation      .=69, ,=70, ;=71, :=72, !=73, ...
101-255        Extended characters     Accented letters, symbols, etc.
```

**Total**: 256 tokens (matching model vocab_size)

---

## Key Principle: Fixed Order

> "We always want to display each character in the same order each time.
> We don't sing the alphabet song different each time we sing it.
> We sing it in the same order each time all the time.
> Same with our text primitives."

The vocabulary order **NEVER changes**:
- Not randomized per training run
- Not dependent on corpus statistics
- Not reordered by frequency
- **Fixed like the alphabet song**

---

## Implementation

### CharTokenizer (`src/data/char_tokenizer.py`)

```python
class CharTokenizer:
    """Character-level tokenizer with fixed vocabulary order."""

    def __init__(self):
        """Initialize with fixed 256-character vocabulary."""
        # Build vocabulary in FIXED order (never changes)
        self.vocab = []

        # 1. Special tokens (0-2)
        self.vocab.extend(['<PAD>', '<UNK>', '<EOS>'])

        # 2. Uppercase letters (3-28)
        self.vocab.extend(list('ABCDEFGHIJKLMNOPQRSTUVWXYZ'))

        # 3. Lowercase letters (29-54)
        self.vocab.extend(list('abcdefghijklmnopqrstuvwxyz'))

        # 4. Digits (55-64)
        self.vocab.extend(list('0123456789'))

        # ... continue to 256 total

        # Create FIXED mappings (never changes)
        self.char_to_id = {char: idx for idx, char in enumerate(self.vocab)}
        self.id_to_char = {idx: char for idx, char in enumerate(self.vocab)}

    def encode(self, text: str) -> List[int]:
        """Encode text to sequential token IDs."""
        return [self.char_to_id.get(char, self.unk_id) for char in text]

    def decode(self, token_ids: List[int]) -> str:
        """Decode token IDs to text."""
        chars = [self.id_to_char.get(tid, '<UNK>') for tid in token_ids]
        return ''.join(chars)
```

### Phase3Dataset Integration

The dataset automatically uses CharTokenizer:

```python
from src.data import Phase3Dataset

dataset = Phase3Dataset(
    db_name='bdh_comprehensive_curriculum',
    sequence_length=256,
    cache_in_memory=True,
    iteration_order_file='training-datasets/comprehensive_iteration_order.json'
)

# Tokenization happens automatically in dataset
input_seq, target_seq = dataset[0]  # Already tokenized with sequential IDs
```

---

## Embedding Space Benefits

With sequential token IDs, the model's embedding layer learns structured representations:

**Spatial Relationships**:
- Uppercase letters cluster together (tokens 3-28)
- Lowercase letters cluster together (tokens 29-54)
- Digits cluster together (tokens 55-64)

**Meaningful Distances**:
- Distance(A, B) = |3 - 4| = 1
- Distance(B, C) = |4 - 5| = 1
- Distance(a, b) = |29 - 30| = 1

**Natural Gradients**:
- Alphabetical order preserved in token space
- Case relationships discoverable (A+26=a)
- Digit sequence naturally ordered

---

## Comparison: UTF-8 vs. Sequential

| Aspect | UTF-8 Bytes | Sequential Tokens |
|--------|-------------|-------------------|
| 'A' token ID | 65 | 3 |
| 'B' token ID | 66 | 4 |
| 'a' token ID | 97 | 29 |
| 'A' to 'B' distance | 1 | 1 |
| 'A' to 'a' distance | 32 | 26 |
| Uppercase range | [65, 90] | [3, 28] |
| Lowercase range | [97, 122] | [29, 54] |
| Digit range | [48, 57] | [55, 64] |
| Semantic structure | ❌ Scattered | ✅ Grouped |
| Learning efficiency | ❌ Arbitrary | ✅ Structured |

---

## Migration from UTF-8

**Previous code** (UTF-8 encoding):
```python
text = "Hello"
sequence = text.encode('utf-8')  # bytes: [72, 101, 108, 108, 111]
char_array = np.frombuffer(sequence, dtype=np.uint8)
```

**New code** (CharTokenizer):
```python
from src.data import CharTokenizer

tokenizer = CharTokenizer()
tokens = tokenizer.encode("Hello")  # [10, 33, 40, 40, 43]
token_array = np.array(tokens, dtype=np.int64)
```

---

## Testing

Verify CharTokenizer works correctly:

```bash
source venv/bin/activate

# Test tokenizer
python -c "
from src.data import CharTokenizer

tokenizer = CharTokenizer()
print(tokenizer.get_vocab_info())

# Test encoding
text = 'Hello World!'
tokens = tokenizer.encode(text)
decoded = tokenizer.decode(tokens)

print(f'Text:    {text}')
print(f'Tokens:  {tokens}')
print(f'Decoded: {decoded}')
assert decoded == text
"

# Test dataset integration
python -c "
from src.data import Phase3Dataset

dataset = Phase3Dataset(
    db_name='bdh_comprehensive_curriculum',
    sequence_length=256,
    cache_in_memory=True,
    iteration_order_file='training-datasets/comprehensive_iteration_order.json'
)

input_seq, target_seq = dataset[0]
print(f'Input shape: {input_seq.shape}')
print(f'Token range: [{input_seq.min()}, {input_seq.max()}]')
print(f'First 10 tokens: {input_seq[:10].tolist()}')

# Decode to verify
decoded = dataset.tokenizer.decode(input_seq[:50].tolist())
print(f'Decoded: {decoded[:60]}')
"
```

---

## Files Changed

**New files**:
- `src/data/char_tokenizer.py` - CharTokenizer implementation
- `docs/architecture/CHARACTER_ENCODING.md` - This document

**Modified files**:
- `src/data/phase3_dataset.py` - Integrated CharTokenizer
- `src/data/__init__.py` - Export CharTokenizer

---

## References

- User request: "We do NOT want ASCII encoding. We only want the fixed order for our 256 primitives."
- User analogy: "We don't sing the alphabet song different each time we sing it."
- Codebase structure: `docs/architecture/CODEBASE_STRUCTURE.md`
- Layer 0 constraint: `docs/architecture/LAYER0_PRIMITIVE_CONSTRAINT.md`
