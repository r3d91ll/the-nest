"""
Component 5: Syllable Extractor

Extract Syllable primitives using CMU Pronouncing Dictionary + fallback.

Created: 2025-11-04
"""

from pathlib import Path
from typing import List
import sys
import re

sys.path.insert(0, str(Path(__file__).parent.parent))

from primitives.data_structures import Word, Syllable


class SyllableExtractor:
    """
    Extract Syllable primitives using CMU dict + fallback.

    Responsibility: Break words into syllable primitives.
    """

    def __init__(self):
        """Load CMU Pronouncing Dictionary."""
        try:
            import nltk
            self.nltk = nltk

            # Try to use CMU dict
            try:
                from nltk.corpus import cmudict
                self.cmudict = cmudict.dict()
                self.has_cmudict = True
            except LookupError:
                print("Downloading CMU Pronouncing Dictionary...")
                self.nltk.download('cmudict', quiet=True)
                from nltk.corpus import cmudict
                self.cmudict = cmudict.dict()
                self.has_cmudict = True

        except ImportError:
            print("Warning: NLTK not installed. Using fallback syllabification only.")
            self.nltk = None
            self.cmudict = {}
            self.has_cmudict = False

    def fallback_syllabify(self, word: str) -> List[str]:
        """
        Fallback syllabification by vowel clusters.

        Algorithm:
            1. Find all vowel clusters (consecutive vowels)
            2. Split on consonants between vowel clusters
            3. Handle edge cases (starts/ends with consonants)

        Args:
            word: Word to syllabify

        Returns:
            List of syllable strings
        """
        word_lower = word.lower()

        # Vowels
        vowels = set('aeiouy')

        # Find vowel positions
        vowel_positions = [i for i, ch in enumerate(word_lower) if ch in vowels]

        if not vowel_positions:
            # No vowels - treat whole word as one syllable
            return [word_lower]

        # Find vowel clusters (consecutive vowels)
        clusters = []
        cluster_start = vowel_positions[0]
        cluster_end = cluster_start

        for pos in vowel_positions[1:]:
            if pos == cluster_end + 1:
                # Consecutive - extend cluster
                cluster_end = pos
            else:
                # Gap - save cluster and start new one
                clusters.append((cluster_start, cluster_end))
                cluster_start = pos
                cluster_end = pos

        # Save last cluster
        clusters.append((cluster_start, cluster_end))

        # Split on consonants between clusters
        syllables = []

        for i, (start, end) in enumerate(clusters):
            if i == 0:
                # First cluster - include leading consonants
                syllable = word_lower[:end+1]
            else:
                # Subsequent clusters - split consonants in middle
                prev_cluster_end = clusters[i-1][1]
                consonant_gap = word_lower[prev_cluster_end+1:start]

                # Split consonants roughly in middle
                split_point = len(consonant_gap) // 2
                syllable = consonant_gap[split_point:] + word_lower[start:end+1]

            # Add trailing consonants if last cluster
            if i == len(clusters) - 1:
                syllable += word_lower[end+1:]

            syllables.append(syllable)

        return syllables

    def extract(self, word: Word) -> List[Syllable]:
        """
        Break word into syllables.

        Strategy:
            1. Try CMU dict lookup
            2. Fallback: Count vowel clusters

        Args:
            word: Word primitive

        Returns:
            List of Syllable primitives
        """
        word_lower = word.text.lower()

        # Try CMU dictionary first
        syllable_strs = []

        if self.has_cmudict and word_lower in self.cmudict:
            # CMU dict uses phonemes with stress markers (0, 1, 2)
            # Each phoneme ending in 0, 1, or 2 indicates a syllable boundary
            phones = self.cmudict[word_lower][0]  # Take first pronunciation

            # Count syllables by counting stress markers
            syllable_count = sum(1 for phone in phones if phone[-1].isdigit())

            # For simplicity, use fallback to get syllable strings
            # (CMU dict doesn't directly give syllable strings)
            syllable_strs = self.fallback_syllabify(word_lower)

            # Adjust to match CMU syllable count if needed
            while len(syllable_strs) < syllable_count:
                syllable_strs.append('')  # Pad if needed

            syllable_strs = syllable_strs[:syllable_count]  # Trim if needed

        else:
            # Use fallback syllabification
            syllable_strs = self.fallback_syllabify(word_lower)

        # Create Syllable primitives
        syllables = []
        for position, syl_text in enumerate(syllable_strs):
            if syl_text:  # Skip empty syllables
                syllable = Syllable(
                    text=syl_text,
                    position=position,
                    is_operation_marker=False,  # Not an operation marker
                    from_word=word.text
                )
                syllables.append(syllable)

        # Ensure at least one syllable
        if not syllables:
            syllables = [Syllable(
                text=word_lower,
                position=0,
                is_operation_marker=False,
                from_word=word.text
            )]

        return syllables


if __name__ == "__main__":
    # Test syllable extractor
    extractor = SyllableExtractor()

    test_words = [
        "mathematical", "reasoning", "philosophy", "arithmetic",
        "multiplication", "programming", "python", "algorithm",
        "the", "and", "is", "beautiful", "complexity"
    ]

    print("Testing Syllable Extractor...")
    print(f"\nCMU Dict available: {extractor.has_cmudict}\n")

    for word_text in test_words:
        # Create dummy Word primitive
        word = Word(
            text=word_text,
            grammar_tag="NN",
            position=0,
            syllables=[]
        )

        syllables = extractor.extract(word)
        syl_strs = [s.text for s in syllables]

        print(f"{word_text:15s} → {'-'.join(syl_strs):30s} ({len(syllables)} syllables)")

    print(f"\n✓ Syllable extraction complete")
