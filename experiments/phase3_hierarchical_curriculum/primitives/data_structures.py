"""
Iteration Constructor Primitives

All primitive data structures used in the iteration constructor.
These are the "Layer 0" building blocks - everything else composes from these.

Created: 2025-11-04
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional


# ============================================================================
# Core Primitives (The "256 Neurons")
# ============================================================================

@dataclass
class TextSegment:
    """
    Raw text chunk from corpus.

    This is the fundamental input primitive - a chunk of bytes from a source file.
    Target size: ~512 bytes per iteration.
    """
    content: bytes           # Raw byte content
    source_file: Path        # Where it came from
    char_offset: int         # Position in source file
    length: int              # Number of bytes

    def __post_init__(self):
        assert len(self.content) == self.length, "content length must match length field"


@dataclass
class CharacterOccurrence:
    """
    Single character's occurrence data.

    One primitive per byte value (0-255).
    Tracks how many times this character appears in the text segment.
    """
    byte_value: int          # 0-255
    position: int            # Position in text segment (first occurrence)
    count_in_segment: int    # How many times this char appears

    def __post_init__(self):
        assert 0 <= self.byte_value <= 255, "byte_value must be 0-255"


@dataclass
class Syllable:
    """
    Phonetic unit.

    First syllable (position=0) is the arithmetic operation marker.
    Subsequent syllables come from vocabulary words.
    """
    text: str                # The syllable (e.g., "mul", "ti", "ply")
    position: int            # 0 = operation marker, 1+ = vocabulary
    is_operation_marker: bool  # TRUE for position 0
    from_word: Optional[str]  # Source word (None for operation marker)

    def __post_init__(self):
        if self.is_operation_marker:
            assert self.position == 0, "operation marker must be position 0"
            assert self.from_word is None, "operation marker has no source word"


@dataclass
class Word:
    """
    Vocabulary item with grammar.

    Extracted from text with POS tagging.
    Each word breaks down into syllables.
    """
    text: str                # The word
    grammar_tag: str         # POS tag (NN, VB, JJ, etc.)
    position: int            # Position in sentence
    syllables: List[Syllable]  # Phonetic breakdown (filled by syllable extractor)


@dataclass
class Sentence:
    """
    Grammatically complete unit.

    Natural boundary for text segmentation.
    """
    text: str                # The sentence
    words: List[Word]        # Vocabulary items
    position: int            # Position in paragraph


@dataclass
class Paragraph:
    """
    Coherent block of sentences.

    Higher-level organization of text.
    """
    text: str                # The paragraph
    sentences: List[Sentence]
    position: int            # Position in document


@dataclass
class Document:
    """
    Source text (book/file).

    Top-level corpus unit.
    """
    title: str               # Book/file name
    source_path: Path        # File location
    specialization: Optional[str]  # logic, math, reason, ethics, civics, programming
    content: bytes           # Full text content


@dataclass
class ArithmeticPrimitive:
    """
    Biomimetic counting operation.

    This is how the model learns arithmetic - not through symbolic tokens,
    but through pattern recognition of occurrence counts + operations.

    The operation cycles every 4 iterations: multiply, subtract, add, divide.
    The accumulated count N persists across all 10,000 iterations.
    """
    operation_type: str      # multiply, subtract, add, divide
    tracked_char_byte: int   # Which character we're counting (0-255)
    accumulated_count: int   # N at START of this iteration
    char_occurrence_count: int  # How many times tracked char appeared
    operation_result: int    # N AFTER operation (becomes next iteration's accumulated_count)

    # Edge case tracking
    had_overflow: bool       # Multiplication exceeded bounds
    went_negative: bool      # Subtraction went below zero
    division_floor: Optional[int]  # Result of integer division
    recovery_action: Optional[str]  # How we recovered from edge case

    def __post_init__(self):
        assert self.operation_type in ['multiply', 'subtract', 'add', 'divide'], \
            f"invalid operation_type: {self.operation_type}"
        assert 0 <= self.tracked_char_byte <= 255, "tracked_char_byte must be 0-255"

    def create_operation_marker(self) -> str:
        """
        Create the operation marker syllable for this iteration.

        Returns:
            String like "×3", "-5", "+7", "÷2"
        """
        symbols = {
            'multiply': '×',
            'subtract': '-',
            'add': '+',
            'divide': '÷'
        }
        return f"{symbols[self.operation_type]}{self.char_occurrence_count}"


# ============================================================================
# Composite (Built from Primitives)
# ============================================================================

@dataclass
class Iteration:
    """
    Complete training iteration - built from primitives.

    This is the composite structure that gets written to PostgreSQL.
    It contains ALL primitives composed together.
    """
    iteration_number: int    # 1-10,000

    # Hierarchical structure (all primitives composed)
    text_segment: TextSegment
    characters: List[CharacterOccurrence]  # Exactly 256 (one per byte value)
    syllables: List[Syllable]              # First = operation marker
    words: List[Word]
    sentences: List[Sentence]
    paragraphs: List[Paragraph]
    documents: List[Document]

    # Arithmetic primitive
    arithmetic: ArithmeticPrimitive

    # Metadata
    specialization_id: Optional[int]  # Which specialization (1-6)
    char_start_offset: int            # Where in corpus this iteration starts
    repetition_count: int             # Repetition pattern count

    def __post_init__(self):
        assert 1 <= self.iteration_number <= 10000, "iteration_number must be 1-10,000"
        assert len(self.characters) == 256, "must have exactly 256 character primitives"
        assert len(self.syllables) > 0, "must have at least one syllable (operation marker)"
        assert self.syllables[0].is_operation_marker, "first syllable must be operation marker"

    def get_operation_marker_syllable(self) -> Syllable:
        """Get the first syllable (arithmetic operation marker)."""
        return self.syllables[0]


# ============================================================================
# Utility Functions
# ============================================================================

def validate_iteration(iteration: Iteration) -> List[str]:
    """
    Validate that an Iteration is correctly constructed.

    Returns:
        List of error messages (empty if valid).
    """
    errors = []

    # Check iteration number
    if not (1 <= iteration.iteration_number <= 10000):
        errors.append(f"iteration_number {iteration.iteration_number} out of range [1, 10000]")

    # Check characters
    if len(iteration.characters) != 256:
        errors.append(f"expected 256 characters, got {len(iteration.characters)}")

    # Check for all byte values 0-255
    byte_values = {ch.byte_value for ch in iteration.characters}
    if byte_values != set(range(256)):
        missing = set(range(256)) - byte_values
        errors.append(f"missing byte values: {sorted(list(missing))[:10]}...")

    # Check operation marker
    if len(iteration.syllables) == 0:
        errors.append("no syllables found")
    elif not iteration.syllables[0].is_operation_marker:
        errors.append("first syllable is not operation marker")

    # Check arithmetic operation cycling
    expected_ops = ['multiply', 'subtract', 'add', 'divide']
    expected_op = expected_ops[(iteration.iteration_number - 1) % 4]
    if iteration.arithmetic.operation_type != expected_op:
        errors.append(
            f"iteration {iteration.iteration_number} should have {expected_op}, "
            f"got {iteration.arithmetic.operation_type}"
        )

    return errors
