"""
Component 4: Vocabulary Extractor

Extract Word primitives with POS (Part-of-Speech) tags.

Uses NLTK for tokenization and tagging.

Created: 2025-11-04
"""

from pathlib import Path
from typing import List
import sys
import re

sys.path.insert(0, str(Path(__file__).parent.parent))

from primitives.data_structures import Word, Syllable


class VocabularyExtractor:
    """
    Extract Word primitives with POS tags.

    Responsibility: Tokenize text and tag each word with its part of speech.
    """

    def __init__(self):
        """Initialize vocabulary extractor with NLTK."""
        try:
            import nltk
            self.nltk = nltk

            # Try to use existing NLTK data, download if missing
            try:
                self.nltk.data.find('tokenizers/punkt')
                self.nltk.data.find('taggers/averaged_perceptron_tagger')
            except LookupError:
                print("Downloading required NLTK data...")
                self.nltk.download('punkt', quiet=True)
                self.nltk.download('averaged_perceptron_tagger', quiet=True)

        except ImportError:
            print("Warning: NLTK not installed. Using simple tokenization.")
            self.nltk = None

    def simple_tokenize(self, text: str) -> List[str]:
        """
        Simple tokenization fallback (if NLTK unavailable).

        Splits on whitespace and punctuation.
        """
        # Split on whitespace and common punctuation
        tokens = re.findall(r'\b\w+\b', text)
        return tokens

    def simple_tag(self, tokens: List[str]) -> List[tuple]:
        """
        Simple POS tagging fallback.

        Just marks everything as 'NN' (noun).
        """
        return [(token, 'NN') for token in tokens]

    def extract(self, text: str) -> List[Word]:
        """
        Tokenize and tag words.

        Args:
            text: Text to extract vocabulary from

        Returns:
            List of Word primitives with grammar_tag set
        """
        # Tokenize
        if self.nltk:
            try:
                tokens = self.nltk.word_tokenize(text)
            except:
                # Fallback to simple tokenization
                tokens = self.simple_tokenize(text)
        else:
            tokens = self.simple_tokenize(text)

        # POS tagging
        if self.nltk:
            try:
                tagged = self.nltk.pos_tag(tokens)
            except:
                # Fallback to simple tagging
                tagged = self.simple_tag(tokens)
        else:
            tagged = self.simple_tag(tokens)

        # Create Word primitives
        words = []
        for position, (token, pos_tag) in enumerate(tagged):
            word = Word(
                text=token,
                grammar_tag=pos_tag,
                position=position,
                syllables=[]  # Will be filled by syllable extractor
            )
            words.append(word)

        return words


if __name__ == "__main__":
    # Test vocabulary extractor
    extractor = VocabularyExtractor()

    test_text = """
    The quick brown fox jumps over the lazy dog. This sentence contains
    every letter of the alphabet. Mathematical reasoning requires careful
    attention to detail and logical consistency.
    """

    print("Testing Vocabulary Extractor...")
    print(f"\nTest text:\n{test_text.strip()}\n")

    words = extractor.extract(test_text)

    print(f"\nExtracted {len(words)} words:")
    for i, word in enumerate(words[:20]):  # Show first 20
        print(f"{i+1:2d}. '{word.text:15s}' [{word.grammar_tag:4s}] (position {word.position})")

    # POS tag statistics
    from collections import Counter
    pos_counts = Counter(w.grammar_tag for w in words)

    print(f"\n=== POS Tag Distribution ===")
    for pos, count in pos_counts.most_common():
        print(f"  {pos:4s}: {count:3d}")

    print(f"\n✓ Vocabulary extraction complete")
