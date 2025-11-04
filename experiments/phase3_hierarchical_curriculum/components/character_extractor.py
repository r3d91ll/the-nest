"""
Component 3: Character Extractor

Extract 256 CharacterOccurrence primitives from text (one per byte value 0-255).

Created: 2025-11-04
"""

from pathlib import Path
from typing import List
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from primitives.data_structures import TextSegment, CharacterOccurrence


class CharacterExtractor:
    """
    Extract CharacterOccurrence primitives from text.

    Responsibility: Take TextSegment and create exactly 256 CharacterOccurrence primitives,
    one for each possible byte value (0-255).
    """

    def extract(self, segment: TextSegment) -> List[CharacterOccurrence]:
        """
        Extract exactly 256 characters (one per byte value 0-255).

        Algorithm:
            1. Count occurrences of each byte value in segment
            2. Find first position of each byte value
            3. Create CharacterOccurrence primitive for each byte (0-255)
            4. If byte doesn't appear, count = 0, position = -1

        Args:
            segment: TextSegment primitive

        Returns:
            List of exactly 256 CharacterOccurrence primitives
        """
        content = segment.content

        # Count occurrences of each byte value
        counts = [0] * 256
        first_positions = [-1] * 256

        for pos, byte_val in enumerate(content):
            counts[byte_val] += 1
            if first_positions[byte_val] == -1:
                first_positions[byte_val] = pos

        # Create CharacterOccurrence primitives for all 256 byte values
        characters = []
        for byte_val in range(256):
            char_occ = CharacterOccurrence(
                byte_value=byte_val,
                position=first_positions[byte_val],
                count_in_segment=counts[byte_val]
            )
            characters.append(char_occ)

        assert len(characters) == 256, f"Expected 256 characters, got {len(characters)}"
        return characters


if __name__ == "__main__":
    # Test character extractor
    from corpus_loader import CorpusLoader
    from text_segmenter import TextSegmenter

    data_dir = Path(__file__).parent.parent / "data"
    loader = CorpusLoader(data_dir)
    segmenter = TextSegmenter(target_size=512)
    extractor = CharacterExtractor()

    print("Testing Character Extractor...")

    # Load one document
    print("\n=== Loading First Document ===")
    documents = loader.load_base_corpus()
    if not documents:
        print("No documents found!")
        sys.exit(1)

    doc = documents[0]
    print(f"Document: {doc.title} ({len(doc.content)} bytes)")

    # Segment it
    print("\n=== Segmenting Document ===")
    segments = segmenter.segment(doc)
    print(f"Created {len(segments)} segments")

    # Extract characters from first segment
    print("\n=== Extracting Characters from First Segment ===")
    segment = segments[0]
    print(f"Segment length: {segment.length} bytes")

    characters = extractor.extract(segment)
    print(f"Extracted {len(characters)} character primitives")

    # Analyze character distribution
    present = [ch for ch in characters if ch.count_in_segment > 0]
    absent = [ch for ch in characters if ch.count_in_segment == 0]

    print(f"\nCharacter statistics:")
    print(f"  Present: {len(present)} byte values")
    print(f"  Absent:  {len(absent)} byte values")

    # Show most common characters
    print(f"\n=== Most Common Characters ===")
    by_count = sorted(characters, key=lambda ch: ch.count_in_segment, reverse=True)

    for i, ch in enumerate(by_count[:20]):
        if ch.count_in_segment == 0:
            break
        char_repr = repr(chr(ch.byte_value)) if 32 <= ch.byte_value < 127 else f"\\x{ch.byte_value:02x}"
        print(f"{i+1:2d}. Byte {ch.byte_value:3d} {char_repr:6s}: {ch.count_in_segment:3d} occurrences (first at pos {ch.position})")

    # Show segment preview
    print(f"\n=== Segment Preview ===")
    preview = segment.content[:200].decode('utf-8', errors='replace').replace('\n', ' ')
    print(preview + "...")

    # Verify all byte values represented
    byte_values = {ch.byte_value for ch in characters}
    assert byte_values == set(range(256)), "Not all byte values represented!"
    print(f"\n✓ All 256 byte values represented")
