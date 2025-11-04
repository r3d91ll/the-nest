"""
Component 7: Iteration Builder

Compose primitives into Iteration composite.

Created: 2025-11-04
"""

from pathlib import Path
from typing import Optional
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from primitives.data_structures import (
    TextSegment, Iteration, Syllable, Sentence, Paragraph, Document
)
from components.character_extractor import CharacterExtractor
from components.vocabulary_extractor import VocabularyExtractor
from components.syllable_extractor import SyllableExtractor
from components.arithmetic_generator import ArithmeticGenerator


class IterationBuilder:
    """
    Build Iteration composite from primitives.

    Responsibility: Compose all extractors to build complete Iteration.
    """

    def __init__(self,
                 char_extractor: CharacterExtractor,
                 vocab_extractor: VocabularyExtractor,
                 syllable_extractor: SyllableExtractor,
                 arithmetic_generator: ArithmeticGenerator):
        """
        Initialize with injected components.

        Args:
            char_extractor: Character occurrence extractor
            vocab_extractor: Vocabulary + POS tagger
            syllable_extractor: Syllable breaker
            arithmetic_generator: Arithmetic primitive generator
        """
        self.char_extractor = char_extractor
        self.vocab_extractor = vocab_extractor
        self.syllable_extractor = syllable_extractor
        self.arithmetic_generator = arithmetic_generator

    def build(self,
              iteration_number: int,
              segment: TextSegment,
              document: Document,
              specialization_id: Optional[int] = None) -> Iteration:
        """
        Build complete Iteration from TextSegment.

        Algorithm:
            1. Extract characters (256 primitives)
            2. Generate arithmetic primitive
            3. Create operation marker syllable
            4. Extract words with grammar tags
            5. Extract syllables for each word
            6. Build sentences, paragraphs (simplified for now)
            7. Compose into Iteration

        Args:
            iteration_number: Current iteration (1-10,000)
            segment: Text segment to process
            document: Source document
            specialization_id: Optional specialization (1-6)

        Returns:
            Complete Iteration composite
        """
        # 1. Extract characters
        characters = self.char_extractor.extract(segment)

        # 2. Generate arithmetic primitive
        arithmetic = self.arithmetic_generator.generate(iteration_number, segment.content)

        # 3. Create operation marker syllable (first syllable)
        operation_marker_text = arithmetic.create_operation_marker()
        operation_marker = Syllable(
            text=operation_marker_text,
            position=0,
            is_operation_marker=True,
            from_word=None
        )

        # 4. Extract words with POS tags
        try:
            text_str = segment.content.decode('utf-8', errors='replace')
        except:
            text_str = segment.content.decode('latin-1', errors='replace')

        words = self.vocab_extractor.extract(text_str)

        # 5. Extract syllables for each word
        all_syllables = [operation_marker]  # Start with operation marker

        for word in words:
            word_syllables = self.syllable_extractor.extract(word)
            # Update positions (offset by 1 for operation marker)
            for syl in word_syllables:
                syl.position = len(all_syllables)
                all_syllables.append(syl)
            # Update word's syllables
            word.syllables = word_syllables

        # 6. Build sentences and paragraphs (simplified)
        # For now, treat entire segment as one sentence, one paragraph
        sentence = Sentence(
            text=text_str,
            words=words,
            position=0
        )

        paragraph = Paragraph(
            text=text_str,
            sentences=[sentence],
            position=0
        )

        # 7. Compose into Iteration
        iteration = Iteration(
            iteration_number=iteration_number,
            text_segment=segment,
            characters=characters,
            syllables=all_syllables,
            words=words,
            sentences=[sentence],
            paragraphs=[paragraph],
            documents=[document],
            arithmetic=arithmetic,
            specialization_id=specialization_id,
            char_start_offset=segment.char_offset,
            repetition_count=1  # No repetition for now
        )

        return iteration


if __name__ == "__main__":
    # Test iteration builder
    from corpus_loader import CorpusLoader
    from text_segmenter import TextSegmenter

    print("Testing Iteration Builder...")

    # Initialize components
    char_extractor = CharacterExtractor()
    vocab_extractor = VocabularyExtractor()
    syllable_extractor = SyllableExtractor()
    arithmetic_generator = ArithmeticGenerator(initial_N=1)

    builder = IterationBuilder(
        char_extractor,
        vocab_extractor,
        syllable_extractor,
        arithmetic_generator
    )

    # Load corpus
    data_dir = Path(__file__).parent.parent / "data"
    loader = CorpusLoader(data_dir)
    segmenter = TextSegmenter(target_size=512)

    print("\n=== Loading First Document ===")
    documents = loader.load_base_corpus()
    if not documents:
        print("No documents found!")
        sys.exit(1)

    doc = documents[0]
    print(f"Document: {doc.title}")

    # Segment
    segments = segmenter.segment(doc)
    print(f"Segments: {len(segments)}")

    # Build first iteration
    print("\n=== Building First Iteration ===")
    iteration = builder.build(
        iteration_number=1,
        segment=segments[0],
        document=doc,
        specialization_id=None
    )

    print(f"\nIteration {iteration.iteration_number}:")
    print(f"  Characters:     {len(iteration.characters)}")
    print(f"  Syllables:      {len(iteration.syllables)}")
    print(f"  Words:          {len(iteration.words)}")
    print(f"  Sentences:      {len(iteration.sentences)}")
    print(f"  Paragraphs:     {len(iteration.paragraphs)}")

    print(f"\nArithmetic Primitive:")
    print(f"  Operation:      {iteration.arithmetic.operation_type}")
    print(f"  Tracked char:   {chr(iteration.arithmetic.tracked_char_byte)} (byte {iteration.arithmetic.tracked_char_byte})")
    print(f"  N before:       {iteration.arithmetic.accumulated_count}")
    print(f"  Occurrences:    {iteration.arithmetic.char_occurrence_count}")
    print(f"  N after:        {iteration.arithmetic.operation_result}")

    print(f"\nOperation Marker:")
    op_marker = iteration.get_operation_marker_syllable()
    print(f"  Syllable:       {op_marker.text}")
    print(f"  Position:       {op_marker.position}")
    print(f"  Is marker:      {op_marker.is_operation_marker}")

    # Validate
    from primitives.data_structures import validate_iteration
    errors = validate_iteration(iteration)
    if errors:
        print(f"\n✗ Validation errors:")
        for error in errors:
            print(f"    - {error}")
    else:
        print(f"\n✓ Iteration valid!")

    print(f"\n✓ Iteration building complete")
