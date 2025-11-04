"""
Component 2: Text Segmenter

Split documents into ~512-byte TextSegment primitives.

Strategy: Find natural boundaries (sentence breaks) near target size.

Created: 2025-11-04
"""

from pathlib import Path
from typing import List
import sys
import re

sys.path.insert(0, str(Path(__file__).parent.parent))

from primitives.data_structures import Document, TextSegment


class TextSegmenter:
    """
    Split documents into TextSegment primitives.

    Responsibility: Take Document primitives and create TextSegment primitives
    of roughly equal size (~512 bytes) at natural boundaries.
    """

    def __init__(self, target_size: int = 512, min_size: int = 256, max_size: int = 768):
        """
        Initialize text segmenter.

        Args:
            target_size: Target segment size in bytes (default: 512)
            min_size: Minimum segment size (default: 256)
            max_size: Maximum segment size (default: 768)
        """
        self.target_size = target_size
        self.min_size = min_size
        self.max_size = max_size

        # Sentence boundary patterns (., !, ?, followed by whitespace or end)
        self.sentence_pattern = re.compile(rb'[.!?][\s\n]+')

    def find_sentence_boundary(self, content: bytes, start: int, target: int) -> int:
        """
        Find nearest sentence boundary to target position.

        Args:
            content: Full document content
            start: Start position for this segment
            target: Target end position

        Returns:
            Actual end position (at sentence boundary if possible)
        """
        # Search window: target ± 128 bytes
        search_start = max(start, target - 128)
        search_end = min(len(content), target + 128)
        search_region = content[search_start:search_end]

        # Find all sentence boundaries in search region
        boundaries = []
        for match in self.sentence_pattern.finditer(search_region):
            boundary_pos = search_start + match.end()
            boundaries.append(boundary_pos)

        if not boundaries:
            # No sentence boundaries found - use target position
            return min(target, len(content))

        # Find boundary closest to target
        closest = min(boundaries, key=lambda b: abs(b - target))
        return closest

    def segment(self, document: Document) -> List[TextSegment]:
        """
        Split document into TextSegment primitives.

        Algorithm:
            1. Start at position 0
            2. Find next segment end (target_size bytes ahead, adjusted to sentence boundary)
            3. Create TextSegment primitive
            4. Repeat until document exhausted

        Args:
            document: Document primitive to segment

        Returns:
            List of TextSegment primitives
        """
        segments = []
        content = document.content
        position = 0

        while position < len(content):
            # Target end position
            target_end = position + self.target_size

            # Find actual end at sentence boundary
            if target_end < len(content):
                actual_end = self.find_sentence_boundary(content, position, target_end)
            else:
                actual_end = len(content)

            # Ensure segment is within size bounds
            segment_size = actual_end - position

            if segment_size < self.min_size and position > 0:
                # Segment too small - extend to min_size
                actual_end = min(position + self.min_size, len(content))
                segment_size = actual_end - position

            if segment_size > self.max_size:
                # Segment too large - hard cut at max_size
                actual_end = position + self.max_size
                segment_size = self.max_size

            # Extract segment content
            segment_content = content[position:actual_end]

            # Create TextSegment primitive
            segment = TextSegment(
                content=segment_content,
                source_file=document.source_path,
                char_offset=position,
                length=len(segment_content)
            )
            segments.append(segment)

            # Move to next segment
            position = actual_end

        return segments

    def segment_all(self, documents: List[Document]) -> List[TextSegment]:
        """
        Segment all documents into TextSegment primitives.

        Args:
            documents: List of Document primitives

        Returns:
            List of all TextSegment primitives
        """
        all_segments = []

        for doc in documents:
            segments = self.segment(doc)
            all_segments.extend(segments)

        return all_segments


if __name__ == "__main__":
    # Test text segmenter
    from corpus_loader import CorpusLoader

    data_dir = Path(__file__).parent.parent / "data"
    loader = CorpusLoader(data_dir)
    segmenter = TextSegmenter(target_size=512)

    print("Testing Text Segmenter...")
    print("\n=== Loading Corpus ===")
    documents = loader.load_all()

    print("\n=== Segmenting Documents ===")
    segments = segmenter.segment_all(documents)

    print(f"\nTotal segments created: {len(segments)}")

    # Analyze segment sizes
    sizes = [seg.length for seg in segments]
    print(f"\nSegment size statistics:")
    print(f"  Min:    {min(sizes)} bytes")
    print(f"  Max:    {max(sizes)} bytes")
    print(f"  Mean:   {sum(sizes) / len(sizes):.1f} bytes")
    print(f"  Median: {sorted(sizes)[len(sizes)//2]} bytes")

    # Count segments by size range
    ranges = [
        (0, 256, "< 256"),
        (256, 384, "256-384"),
        (384, 512, "384-512"),
        (512, 640, "512-640"),
        (640, 768, "640-768"),
        (768, float('inf'), "> 768")
    ]

    print(f"\nSegment size distribution:")
    for min_s, max_s, label in ranges:
        count = sum(1 for s in sizes if min_s <= s < max_s)
        pct = 100.0 * count / len(sizes)
        print(f"  {label:10s}: {count:4d} ({pct:5.1f}%)")

    # Show first 3 segments
    print(f"\n=== First 3 Segments ===")
    for i, seg in enumerate(segments[:3]):
        preview = seg.content[:100].decode('utf-8', errors='replace').replace('\n', ' ')
        print(f"\nSegment {i+1}:")
        print(f"  Source: {seg.source_file.name}")
        print(f"  Offset: {seg.char_offset}")
        print(f"  Length: {seg.length} bytes")
        print(f"  Preview: {preview}...")
