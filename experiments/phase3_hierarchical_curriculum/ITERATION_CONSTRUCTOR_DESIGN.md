# Iteration Constructor Design

**Status**: Architecture design (2025-11-04)

**Purpose**: Transform corpus text into PostgreSQL hierarchical structure with biomimetic arithmetic primitive

---

## Core Insight

**The iteration constructor is NOT a monolithic pipeline - it's a compositional system built from well-defined primitives.**

Just as BDH has Layer 0 (256 primitives) → Layers 1+ (compositional growth), our data pipeline has:
- **Core Primitives**: Text, Character, Syllable, Word, Sentence, Paragraph, Document, Arithmetic
- **Iteration**: Compositional structure built from these primitives

---

## The "256 Primitives" - Core Abstractions

### 1. Text Segment (Primitive)
```python
@dataclass
class TextSegment:
    """Raw text chunk from corpus."""
    content: bytes           # Raw byte content
    source_file: Path        # Where it came from
    char_offset: int         # Position in source file
    length: int              # Number of bytes
```

**Why bytes?** Model uses byte-level encoding (0-255 vocabulary). No Unicode complications.

### 2. Character Occurrence (Primitive)
```python
@dataclass
class CharacterOccurrence:
    """Single character's occurrence data."""
    byte_value: int          # 0-255
    position: int            # Position in text segment
    count_in_segment: int    # How many times this char appears
```

### 3. Syllable (Primitive)
```python
@dataclass
class Syllable:
    """Phonetic unit."""
    text: str                # The syllable (e.g., "mul", "ti", "ply")
    position: int            # 0 = operation marker, 1+ = vocabulary
    is_operation_marker: bool  # First syllable = arithmetic operation
    from_word: Optional[str]  # Source word (None for operation marker)
```

### 4. Word (Primitive)
```python
@dataclass
class Word:
    """Vocabulary item with grammar."""
    text: str                # The word
    grammar_tag: str         # POS tag (noun, verb, adj, etc.)
    position: int            # Position in sentence
    syllables: List[Syllable]  # Phonetic breakdown
```

### 5. Sentence (Primitive)
```python
@dataclass
class Sentence:
    """Grammatically complete unit."""
    text: str                # The sentence
    words: List[Word]        # Vocabulary items
    position: int            # Position in paragraph
```

### 6. Paragraph (Primitive)
```python
@dataclass
class Paragraph:
    """Coherent block of sentences."""
    text: str                # The paragraph
    sentences: List[Sentence]
    position: int            # Position in document
```

### 7. Document (Primitive)
```python
@dataclass
class Document:
    """Source text (book/file)."""
    title: str               # Book/file name
    source_path: Path        # File location
    specialization: Optional[str]  # logic, math, reason, etc.
    content: bytes           # Full text content
```

### 8. Arithmetic Primitive (Primitive)
```python
@dataclass
class ArithmeticPrimitive:
    """Biomimetic counting operation."""
    operation_type: str      # multiply, subtract, add, divide
    tracked_char_byte: int   # Which character (0-255)
    accumulated_count: int   # N at START
    char_occurrence_count: int  # How many times char appeared
    operation_result: int    # N AFTER operation

    # Edge cases
    had_overflow: bool
    went_negative: bool
    division_floor: Optional[int]
    recovery_action: Optional[str]
```

### 9. Iteration (Composite)
```python
@dataclass
class Iteration:
    """Complete training iteration - built from primitives."""
    iteration_number: int    # 1-10,000

    # Hierarchical structure (ALL primitives composed)
    text_segment: TextSegment
    characters: List[CharacterOccurrence]  # 256 per iteration
    syllables: List[Syllable]              # First = operation marker
    words: List[Word]
    sentences: List[Sentence]
    paragraphs: List[Paragraph]
    documents: List[Document]

    # Arithmetic primitive
    arithmetic: ArithmeticPrimitive

    # Metadata
    specialization_id: Optional[int]
    char_start_offset: int
    repetition_count: int
```

---

## Component Architecture

### Component 1: Corpus Loader
**Responsibility**: Load text from files

```python
class CorpusLoader:
    """Load corpus files (books, code) into TextSegments."""

    def load_file(self, path: Path) -> Document:
        """Load single file into Document primitive."""
        pass

    def load_specialization(self, name: str) -> List[Document]:
        """Load all files for a specialization."""
        pass

    def load_all(self) -> List[Document]:
        """Load entire corpus."""
        pass
```

### Component 2: Text Segmenter
**Responsibility**: Split text into iteration-sized chunks

```python
class TextSegmenter:
    """Split documents into TextSegment primitives."""

    def __init__(self, target_size: int = 512):
        """Target: ~512 bytes per iteration."""
        self.target_size = target_size

    def segment(self, document: Document) -> List[TextSegment]:
        """Split document into segments."""
        pass
```

**Strategy**: Natural boundaries (sentence breaks) near target size.

### Component 3: Character Extractor
**Responsibility**: Extract 256 character primitives per iteration

```python
class CharacterExtractor:
    """Extract CharacterOccurrence primitives from text."""

    def extract(self, segment: TextSegment) -> List[CharacterOccurrence]:
        """
        Extract exactly 256 characters (one per byte value 0-255).

        Returns:
            256 CharacterOccurrence primitives, one per byte value.
            If char doesn't appear, count_in_segment = 0.
        """
        pass
```

### Component 4: Vocabulary Extractor
**Responsibility**: Extract Word primitives with grammar tags

```python
class VocabularyExtractor:
    """Extract Word primitives with POS tags."""

    def __init__(self):
        """Initialize with NLTK tagger."""
        import nltk
        self.tokenizer = nltk.word_tokenize
        self.tagger = nltk.pos_tag

    def extract(self, text: str) -> List[Word]:
        """
        Tokenize and tag words.

        Returns:
            List of Word primitives with grammar_tag set.
        """
        pass
```

### Component 5: Syllable Extractor
**Responsibility**: Extract Syllable primitives

```python
class SyllableExtractor:
    """Extract Syllable primitives using CMU dict + fallback."""

    def __init__(self):
        """Load CMU Pronouncing Dictionary."""
        import nltk
        self.cmudict = nltk.corpus.cmudict.dict()

    def extract(self, word: Word) -> List[Syllable]:
        """
        Break word into syllables.

        Strategy:
            1. Try CMU dict lookup
            2. Fallback: Count vowel clusters

        Returns:
            List of Syllable primitives.
        """
        pass

    def fallback_syllabify(self, word: str) -> List[str]:
        """Fallback syllabification by vowel clusters."""
        pass
```

### Component 6: Arithmetic Generator
**Responsibility**: Generate ArithmeticPrimitive

```python
class ArithmeticGenerator:
    """Generate ArithmeticPrimitive for iteration."""

    def __init__(self):
        self.current_N = 1  # Persistent accumulated count
        self.common_chars = [ord(c) for c in 'etaoinshrdlcumwfgypbvkjxqz']

    def generate(self,
                 iteration_number: int,
                 text: bytes) -> ArithmeticPrimitive:
        """
        Generate arithmetic primitive for this iteration.

        Algorithm:
            1. Determine operation (cycles every 4: ×, -, +, ÷)
            2. Select character to track (rotate through common chars)
            3. Count occurrences in text
            4. Apply operation: N_new = N_old OP occurrence_count
            5. Handle edge cases (negative, overflow, div-by-zero)
            6. Update self.current_N for next iteration

        Returns:
            ArithmeticPrimitive with all fields set.
        """
        pass
```

### Component 7: Iteration Builder
**Responsibility**: Compose primitives into Iteration

```python
class IterationBuilder:
    """Build Iteration composite from primitives."""

    def __init__(self,
                 char_extractor: CharacterExtractor,
                 vocab_extractor: VocabularyExtractor,
                 syllable_extractor: SyllableExtractor,
                 arithmetic_generator: ArithmeticGenerator):
        """Inject primitive extractors."""
        self.char_extractor = char_extractor
        self.vocab_extractor = vocab_extractor
        self.syllable_extractor = syllable_extractor
        self.arithmetic_generator = arithmetic_generator

    def build(self,
              iteration_number: int,
              segment: TextSegment,
              specialization_id: Optional[int] = None) -> Iteration:
        """
        Build complete Iteration from TextSegment.

        Algorithm:
            1. Extract characters (256 primitives)
            2. Extract words with grammar tags
            3. Extract syllables for each word
            4. Create operation marker (first syllable)
            5. Generate arithmetic primitive
            6. Compose into Iteration

        Returns:
            Complete Iteration composite.
        """
        pass
```

### Component 8: PostgreSQL Populator
**Responsibility**: Write Iteration to database

```python
class IterationPopulator:
    """Populate PostgreSQL from Iteration composite."""

    def __init__(self, conn: psycopg2.connection):
        """Initialize with database connection."""
        self.conn = conn

    def populate(self, iteration: Iteration) -> int:
        """
        Write Iteration to PostgreSQL.

        Algorithm:
            1. INSERT INTO iterations (main row)
            2. INSERT INTO iteration_characters (256 rows)
            3. INSERT INTO iteration_syllables (first = operation marker)
            4. INSERT INTO iteration_words
            5. INSERT INTO iteration_sentences
            6. INSERT INTO iteration_paragraphs
            7. INSERT INTO iteration_documents
            8. COMMIT transaction

        Returns:
            iteration_id (primary key)
        """
        pass
```

---

## Main Orchestrator

### Iteration Constructor (Compositional)

```python
class IterationConstructor:
    """
    Main orchestrator - composes all primitives.

    This is NOT a monolithic pipeline.
    It's a composition of well-defined primitive extractors.
    """

    def __init__(self, db_conn: psycopg2.connection):
        # Initialize all component primitives
        self.corpus_loader = CorpusLoader()
        self.text_segmenter = TextSegmenter(target_size=512)
        self.char_extractor = CharacterExtractor()
        self.vocab_extractor = VocabularyExtractor()
        self.syllable_extractor = SyllableExtractor()
        self.arithmetic_generator = ArithmeticGenerator()

        # Composites
        self.iteration_builder = IterationBuilder(
            self.char_extractor,
            self.vocab_extractor,
            self.syllable_extractor,
            self.arithmetic_generator
        )
        self.populator = IterationPopulator(db_conn)

    def construct_all(self, max_iterations: int = 10000):
        """
        Main entry point: Generate all 10,000 iterations.

        Algorithm:
            1. Load corpus (all documents)
            2. Segment into ~512-byte chunks
            3. Assign specializations based on source
            4. For each segment:
                a. Build Iteration composite
                b. Populate PostgreSQL
                c. Report progress
            5. Validate coverage
        """
        pass

    def construct_iteration(self,
                           iteration_number: int,
                           segment: TextSegment,
                           specialization_id: Optional[int]) -> int:
        """
        Construct single iteration and write to database.

        Returns:
            iteration_id (database primary key)
        """
        iteration = self.iteration_builder.build(
            iteration_number,
            segment,
            specialization_id
        )
        return self.populator.populate(iteration)
```

---

## Implementation Strategy

### Phase 1: Build Primitives (Components 1-6)
1. ✅ Corpus Loader - Load files into Document primitives
2. ✅ Text Segmenter - Split into TextSegment primitives
3. ✅ Character Extractor - 256 CharacterOccurrence primitives
4. ✅ Vocabulary Extractor - Word primitives with POS tags
5. ✅ Syllable Extractor - Syllable primitives (CMU + fallback)
6. ✅ Arithmetic Generator - ArithmeticPrimitive with operation cycling

### Phase 2: Build Composites (Components 7-8)
7. ✅ Iteration Builder - Compose primitives into Iteration
8. ✅ PostgreSQL Populator - Write Iteration to database

### Phase 3: Main Orchestrator
9. ✅ Iteration Constructor - Compose all components

### Phase 4: Testing & Validation
10. ✅ Test with 10 iterations (validation batch)
11. ✅ Verify database correctness
12. ✅ Check arithmetic primitive cycling
13. ✅ Validate character occurrence counts
14. ✅ Run full 10,000 iteration population

---

## Key Design Decisions

### Why Primitives First?

> "Just like with our pedagogy we have to establish a solid foundation architectural for us to grow into that eventual application. Our immediate steps now need to prepare us for the expansion latter. We need our applications primitives defined at this stage because going back means a redo." - User

**If we define primitives correctly NOW:**
- ✅ Easy to add new extractors (e.g., semantic embeddings later)
- ✅ Easy to swap implementations (e.g., better syllabification)
- ✅ Easy to test components in isolation
- ✅ Easy to parallelize population (each primitive independent)

**If we build monolithic pipeline:**
- ❌ Hard to extend
- ❌ Hard to test
- ❌ Hard to optimize
- ❌ Refactoring = complete rewrite

### Why Compositional?

**All features built from primitives**:
- Iteration = TextSegment + Characters + Syllables + Words + Sentences + Paragraphs + Documents + Arithmetic
- No special cases
- No bypass logic
- Pure composition

### Why Inject Dependencies?

```python
IterationBuilder(
    char_extractor,      # Inject primitive
    vocab_extractor,     # Inject primitive
    syllable_extractor,  # Inject primitive
    arithmetic_generator # Inject primitive
)
```

**Benefits:**
- Easy to test (mock dependencies)
- Easy to swap implementations
- No tight coupling
- Single Responsibility Principle

---

## File Structure

```
phase3_hierarchical_curriculum/
├── ITERATION_CONSTRUCTOR_DESIGN.md  # This file
├── iteration_constructor.py         # Main orchestrator
├── components/
│   ├── __init__.py
│   ├── corpus_loader.py             # Component 1
│   ├── text_segmenter.py            # Component 2
│   ├── character_extractor.py       # Component 3
│   ├── vocabulary_extractor.py      # Component 4
│   ├── syllable_extractor.py        # Component 5
│   ├── arithmetic_generator.py      # Component 6
│   ├── iteration_builder.py         # Component 7
│   └── iteration_populator.py       # Component 8
└── primitives/
    ├── __init__.py
    └── data_structures.py           # All @dataclass primitives
```

---

## Next Steps

1. **Create file structure** (primitives + components directories)
2. **Implement primitives** (data_structures.py with all @dataclass definitions)
3. **Implement Component 1** (corpus_loader.py)
4. **Implement Component 2** (text_segmenter.py)
5. **Implement Component 3** (character_extractor.py)
6. **Implement Component 4** (vocabulary_extractor.py)
7. **Implement Component 5** (syllable_extractor.py)
8. **Implement Component 6** (arithmetic_generator.py)
9. **Implement Component 7** (iteration_builder.py)
10. **Implement Component 8** (iteration_populator.py)
11. **Implement Main Orchestrator** (iteration_constructor.py)
12. **Test with 10 iterations** (validation batch)
13. **Run full population** (10,000 iterations)

---

**Status**: Architecture complete. Ready to implement primitives.

**Philosophy**: Define primitives correctly once, build everything else compositionally. No bypass. No monolithic pipelines. Pure composition.
