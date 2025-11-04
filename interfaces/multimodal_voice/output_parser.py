"""
Model output parser: Detect and parse different types of model outputs.

The model can output:
1. Plain text (conversation)
2. Phonetics ([PRONUNCIATION] + ARPABET phonemes)
3. Image descriptions ([IMAGE:id] + caption)
4. Audio spectrograms ([AUDIO:label] + ASCII grid)
"""

import re
from typing import Dict, List, Optional
from dataclasses import dataclass


@dataclass
class ParsedOutput:
    """Structured representation of model output."""
    output_type: str  # 'text', 'phonetic', 'image', 'audio', 'mixed'
    text_content: Optional[str] = None
    phonetics: Optional[List[Dict[str, str]]] = None  # List of {word, phonemes}
    images: Optional[List[Dict[str, str]]] = None  # List of {id, caption}
    audio_specs: Optional[List[Dict[str, str]]] = None  # List of {label, spectrogram}
    raw_output: str = ""


class OutputParser:
    """Parse model outputs into structured format."""

    # Regex patterns for different output types
    PRONUNCIATION_PATTERN = r'\[PRONUNCIATION\]\s*Word:\s*([^\n]+)\s*Phonetics:\s*([^\n]+)'
    IMAGE_PATTERN = r'\[IMAGE:([^\]]+)\]\s*([^\[]+)'
    AUDIO_PATTERN = r'\[AUDIO:([^\]]+)\]\s*((?:[0-9\n]+)+)\s*\[/AUDIO_WORD\]'

    def parse(self, output: str) -> ParsedOutput:
        """
        Parse model output and determine its type.

        Returns:
            ParsedOutput object with structured content
        """
        parsed = ParsedOutput(output_type='text', raw_output=output)

        # Check for phonetics
        phonetics = self._extract_phonetics(output)
        if phonetics:
            parsed.phonetics = phonetics

        # Check for images
        images = self._extract_images(output)
        if images:
            parsed.images = images

        # Check for audio
        audio_specs = self._extract_audio(output)
        if audio_specs:
            parsed.audio_specs = audio_specs

        # Determine primary output type
        if phonetics and not images and not audio_specs:
            parsed.output_type = 'phonetic'
        elif images and not phonetics and not audio_specs:
            parsed.output_type = 'image'
        elif audio_specs and not phonetics and not images:
            parsed.output_type = 'audio'
        elif phonetics or images or audio_specs:
            parsed.output_type = 'mixed'
        else:
            parsed.output_type = 'text'
            parsed.text_content = self._extract_clean_text(output)

        return parsed

    def _extract_phonetics(self, text: str) -> Optional[List[Dict[str, str]]]:
        """Extract phonetic pronunciations from output."""
        matches = re.findall(self.PRONUNCIATION_PATTERN, text, re.MULTILINE)
        if not matches:
            return None

        phonetics = []
        for word, phonemes in matches:
            phonetics.append({
                'word': word.strip(),
                'phonemes': phonemes.strip()
            })
        return phonetics

    def _extract_images(self, text: str) -> Optional[List[Dict[str, str]]]:
        """Extract image descriptions from output."""
        matches = re.findall(self.IMAGE_PATTERN, text)
        if not matches:
            return None

        images = []
        for image_id, caption in matches:
            images.append({
                'id': image_id.strip(),
                'caption': caption.strip()
            })
        return images

    def _extract_audio(self, text: str) -> Optional[List[Dict[str, str]]]:
        """Extract audio spectrograms from output."""
        matches = re.findall(self.AUDIO_PATTERN, text, re.DOTALL)
        if not matches:
            return None

        audio_specs = []
        for label, spectrogram in matches:
            audio_specs.append({
                'label': label.strip(),
                'spectrogram': spectrogram.strip()
            })
        return audio_specs

    def _extract_clean_text(self, text: str) -> str:
        """Extract plain text, removing any markup tags."""
        # Remove all markup tags
        clean = re.sub(r'\[PRONUNCIATION\].*?\n.*?\n.*?\n', '', text, flags=re.DOTALL)
        clean = re.sub(r'\[IMAGE:[^\]]+\]', '', clean)
        clean = re.sub(r'\[AUDIO:[^\]]+\].*?\[/AUDIO_(?:WORD|SOUND)\]', '', clean, flags=re.DOTALL)
        clean = clean.strip()
        return clean if clean else text

    def format_for_display(self, parsed: ParsedOutput) -> str:
        """Format parsed output for human-readable display."""
        parts = []

        if parsed.output_type == 'text':
            return parsed.text_content or parsed.raw_output

        if parsed.phonetics:
            parts.append("🔊 Phonetics:")
            for p in parsed.phonetics:
                parts.append(f"  • {p['word']} → {p['phonemes']}")

        if parsed.images:
            parts.append("\n🖼️  Images:")
            for img in parsed.images:
                parts.append(f"  • [{img['id']}] {img['caption']}")

        if parsed.audio_specs:
            parts.append("\n🎵 Audio:")
            for audio in parsed.audio_specs:
                parts.append(f"  • {audio['label']} (spectrogram: {len(audio['spectrogram'])} chars)")

        if not parts:
            return parsed.raw_output

        return '\n'.join(parts)


def test_parser():
    """Test the output parser with sample outputs."""
    parser = OutputParser()

    # Test 1: Plain text
    print("=" * 60)
    print("Test 1: Plain text")
    output1 = "Hello! How can I help you today?"
    parsed1 = parser.parse(output1)
    print(f"Type: {parsed1.output_type}")
    print(f"Content: {parser.format_for_display(parsed1)}")

    # Test 2: Phonetics
    print("\n" + "=" * 60)
    print("Test 2: Phonetics")
    output2 = "[PRONUNCIATION]\nWord: HELLO\nPhonetics: HH AH L OW"
    parsed2 = parser.parse(output2)
    print(f"Type: {parsed2.output_type}")
    print(f"Content:\n{parser.format_for_display(parsed2)}")

    # Test 3: Image
    print("\n" + "=" * 60)
    print("Test 3: Image")
    output3 = "[IMAGE:000000123]\nA cat sitting on a windowsill"
    parsed3 = parser.parse(output3)
    print(f"Type: {parsed3.output_type}")
    print(f"Content:\n{parser.format_for_display(parsed3)}")

    # Test 4: Audio
    print("\n" + "=" * 60)
    print("Test 4: Audio")
    output4 = "[AUDIO:speech]\n7877777777776640000000000000\n7877777777776540000000000000\n[/AUDIO_WORD]"
    parsed4 = parser.parse(output4)
    print(f"Type: {parsed4.output_type}")
    print(f"Content:\n{parser.format_for_display(parsed4)}")

    # Test 5: Mixed
    print("\n" + "=" * 60)
    print("Test 5: Mixed content")
    output5 = """Here's the pronunciation:
[PRONUNCIATION]
Word: WORLD
Phonetics: W ER L D

And here's an image:
[IMAGE:000456]
A beautiful sunset over mountains
"""
    parsed5 = parser.parse(output5)
    print(f"Type: {parsed5.output_type}")
    print(f"Content:\n{parser.format_for_display(parsed5)}")


if __name__ == "__main__":
    test_parser()
