"""
BDH Character Tokenizer

Fixed vocabulary with sequential token IDs (0, 1, 2, 3...).
The vocabulary order is ALWAYS the same (like singing the alphabet song).

Key principle: Token IDs are sequential, not arbitrary ASCII codes.
- "A" = token 0 (first in vocab), NOT ASCII 65
- "B" = token 1 (second in vocab), NOT ASCII 66
- This creates meaningful, sequential embeddings.
"""

from typing import List, Dict
import json
from pathlib import Path


class CharTokenizer:
    """
    Character-level tokenizer with fixed vocabulary order.

    Vocabulary is always presented in the same order:
    1. Uppercase letters (A-Z)
    2. Lowercase letters (a-z)
    3. Digits (0-9)
    4. Common punctuation and whitespace
    5. Special tokens (PAD, UNK)

    Total: 256 tokens (matching our model's vocab_size)
    """

    def __init__(self):
        """Initialize with fixed 256-character vocabulary."""

        # Build vocabulary in FIXED order (never changes)
        self.vocab = []

        # 1. Special tokens (0-2)
        self.vocab.extend(['<PAD>', '<UNK>', '<EOS>'])  # 3 tokens

        # 2. Uppercase letters (3-28)
        self.vocab.extend(list('ABCDEFGHIJKLMNOPQRSTUVWXYZ'))  # 26 tokens

        # 3. Lowercase letters (29-54)
        self.vocab.extend(list('abcdefghijklmnopqrstuvwxyz'))  # 26 tokens

        # 4. Digits (55-64)
        self.vocab.extend(list('0123456789'))  # 10 tokens

        # 5. Common whitespace (65-68)
        self.vocab.extend([' ', '\n', '\t', '\r'])  # 4 tokens

        # 6. Common punctuation (69-100)
        self.vocab.extend(list('.,;:!?\'"()[]{}'))  # 15 tokens
        self.vocab.extend(list('-_=+*/%&|<>'))  # 13 tokens
        self.vocab.extend(['\\', '#', '@', '$', '^', '~', '`'])  # 7 tokens

        # 7. Fill remaining with most common symbols (101-255)
        remaining = [
            '§', '¶', '©', '®', '™', '°', '±', '×', '÷',
            '¢', '£', '¥', '€', '¤',
            '←', '→', '↑', '↓', '↔', '↕',
            '•', '·', '…', '‰', '′', '″',
            '¡', '¿', 'ª', 'º',
            'À', 'Á', 'Â', 'Ã', 'Ä', 'Å', 'Æ', 'Ç',
            'È', 'É', 'Ê', 'Ë', 'Ì', 'Í', 'Î', 'Ï',
            'Ð', 'Ñ', 'Ò', 'Ó', 'Ô', 'Õ', 'Ö', '×',
            'Ø', 'Ù', 'Ú', 'Û', 'Ü', 'Ý', 'Þ', 'ß',
            'à', 'á', 'â', 'ã', 'ä', 'å', 'æ', 'ç',
            'è', 'é', 'ê', 'ë', 'ì', 'í', 'î', 'ï',
            'ð', 'ñ', 'ò', 'ó', 'ô', 'õ', 'ö', '÷',
            'ø', 'ù', 'ú', 'û', 'ü', 'ý', 'þ', 'ÿ',
        ]

        # Add as many as needed to reach 256
        needed = 256 - len(self.vocab)
        self.vocab.extend(remaining[:needed])

        # Pad with more special tokens if needed
        while len(self.vocab) < 256:
            self.vocab.append(f'<UNUSED_{len(self.vocab)}>')

        # Create mappings (FIXED - never changes)
        self.char_to_id: Dict[str, int] = {char: idx for idx, char in enumerate(self.vocab)}
        self.id_to_char: Dict[int, str] = {idx: char for idx, char in enumerate(self.vocab)}

        # Special token IDs
        self.pad_id = 0
        self.unk_id = 1
        self.eos_id = 2

        assert len(self.vocab) == 256, f"Vocabulary must be exactly 256 tokens, got {len(self.vocab)}"

    def encode(self, text: str) -> List[int]:
        """
        Encode text to token IDs.

        Args:
            text: Input text

        Returns:
            List of token IDs (0-255)
        """
        return [self.char_to_id.get(char, self.unk_id) for char in text]

    def decode(self, token_ids: List[int]) -> str:
        """
        Decode token IDs to text.

        Args:
            token_ids: List of token IDs

        Returns:
            Decoded text string
        """
        chars = [self.id_to_char.get(tid, '<UNK>') for tid in token_ids]
        return ''.join(chars)

    def encode_batch(self, texts: List[str], max_length: int = 256,
                     pad: bool = True) -> List[List[int]]:
        """
        Encode multiple texts to token IDs.

        Args:
            texts: List of input texts
            max_length: Maximum sequence length
            pad: Whether to pad sequences to max_length

        Returns:
            List of token ID sequences
        """
        encoded = []
        for text in texts:
            ids = self.encode(text)[:max_length]  # Truncate

            if pad and len(ids) < max_length:
                ids = ids + [self.pad_id] * (max_length - len(ids))

            encoded.append(ids)

        return encoded

    def save_vocab(self, path: Path):
        """Save vocabulary to JSON file."""
        vocab_data = {
            'vocab': self.vocab,
            'vocab_size': len(self.vocab),
            'special_tokens': {
                'pad_id': self.pad_id,
                'unk_id': self.unk_id,
                'eos_id': self.eos_id
            }
        }

        with open(path, 'w') as f:
            json.dump(vocab_data, f, indent=2, ensure_ascii=False)

    def get_vocab_info(self) -> str:
        """Get human-readable vocabulary information."""
        info = []
        info.append("BDH Character Tokenizer - Fixed Vocabulary")
        info.append("=" * 60)
        info.append(f"Vocabulary Size: {len(self.vocab)}")
        info.append("")
        info.append("Token Ranges:")
        info.append(f"  0-2:    Special tokens (<PAD>, <UNK>, <EOS>)")
        info.append(f"  3-28:   Uppercase (A-Z)")
        info.append(f"  29-54:  Lowercase (a-z)")
        info.append(f"  55-64:  Digits (0-9)")
        info.append(f"  65-68:  Whitespace (space, newline, tab, carriage return)")
        info.append(f"  69-100: Punctuation & symbols")
        info.append(f"  101+:   Extended characters")
        info.append("")
        info.append("Examples:")
        info.append(f"  'A' -> token {self.char_to_id['A']} (first uppercase letter)")
        info.append(f"  'a' -> token {self.char_to_id['a']} (first lowercase letter)")
        info.append(f"  '0' -> token {self.char_to_id['0']} (first digit)")
        info.append(f"  ' ' -> token {self.char_to_id[' ']} (space)")

        return '\n'.join(info)


def create_tokenizer() -> CharTokenizer:
    """Factory function to create tokenizer (ensures consistency)."""
    return CharTokenizer()


if __name__ == "__main__":
    # Test the tokenizer
    tokenizer = create_tokenizer()

    print(tokenizer.get_vocab_info())
    print()

    # Test encoding
    test_text = "Hello World! 123"
    print(f"Test text: {test_text}")

    encoded = tokenizer.encode(test_text)
    print(f"Encoded: {encoded}")

    decoded = tokenizer.decode(encoded)
    print(f"Decoded: {decoded}")

    assert decoded == test_text, "Encoding/decoding mismatch!"
    print("\n✓ Tokenizer test passed!")

    # Show first 100 tokens
    print("\nFirst 100 tokens in vocabulary:")
    for i in range(100):
        char = tokenizer.id_to_char[i]
        print(f"  Token {i:3d}: '{char}'")
