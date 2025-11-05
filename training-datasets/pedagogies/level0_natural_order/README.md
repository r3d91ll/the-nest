# Level 0: Natural Order Pedagogy

**Pedagogical Technique**: Sequential Character Primitives

**Philosophy**:
Present the 256 character primitives in their natural, fixed order (like the alphabet song).
This establishes the fundamental building blocks in a consistent, memorable sequence.

**Content**:
- Special tokens: `<PAD>`, `<UNK>`, `<EOS>` (tokens 0-2)
- Uppercase letters: A-Z (tokens 3-28)
- Lowercase letters: a-z (tokens 29-54)
- Digits: 0-9 (tokens 55-64)
- Whitespace: space, newline, tab, return (tokens 65-68)
- Common punctuation and symbols (tokens 69-100)
- Extended characters (tokens 101-255)

**Total Iterations**: 3,000

**Source Files**:
- `syllables.jsonl` - Basic character patterns
- `math_primitives.jsonl` - Simple arithmetic with primitives
- `math-primitives/arithmetic/simple.txt` - Basic calculations
- `arithmetic/level0.jsonl` - Arithmetic primitives

**Rationale**:
Just as humans learn the alphabet in a fixed order before forming words, the model
learns character primitives in sequential token ID order. This creates structured
embeddings where related characters cluster naturally.

**Key Principle**:
The vocabulary order NEVER changes - always presented in the same sequence,
establishing a stable foundation for all higher-level learning.

---

**Created**: 2025-11-04
**Status**: Active (default Level 0 pedagogy)
