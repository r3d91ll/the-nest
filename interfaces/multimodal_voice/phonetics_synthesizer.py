"""
Phonetics synthesizer: Convert ARPABET phonemes to speech audio.

This module converts the model's phonetic output (ARPABET format) back to speech,
allowing you to hear what the model is "saying".
"""

import subprocess
import tempfile
from pathlib import Path
from typing import Optional
import re


class PhoneticsSynthesizer:
    """Synthesize speech from ARPABET phonemes."""

    # ARPABET to eSpeak phoneme mapping (approximate)
    # eSpeak uses X-SAMPA/IPA-like notation
    ARPABET_TO_ESPEAK = {
        # Vowels
        'AA': 'A:',  # father
        'AE': '{',   # cat
        'AH': 'V',   # cut
        'AO': 'O:',  # caught
        'AW': 'aU',  # how
        'AY': 'aI',  # hide
        'EH': 'E',   # red
        'ER': '3:',  # her
        'EY': 'eI',  # say
        'IH': 'I',   # sit
        'IY': 'i:',  # see
        'OW': 'oU',  # go
        'OY': 'OI',  # boy
        'UH': 'U',   # good
        'UW': 'u:',  # too

        # Consonants
        'B': 'b',
        'CH': 'tS',
        'D': 'd',
        'DH': 'D',   # this
        'F': 'f',
        'G': 'g',
        'HH': 'h',
        'JH': 'dZ',  # judge
        'K': 'k',
        'L': 'l',
        'M': 'm',
        'N': 'n',
        'NG': 'N',   # sing
        'P': 'p',
        'R': 'r',
        'S': 's',
        'SH': 'S',   # ship
        'T': 't',
        'TH': 'T',   # think
        'V': 'v',
        'W': 'w',
        'Y': 'j',
        'Z': 'z',
        'ZH': 'Z',   # measure
    }

    def __init__(self, use_espeak: bool = True):
        """
        Initialize synthesizer.

        Args:
            use_espeak: If True, use eSpeak for synthesis. If False, use festival (requires installation)
        """
        self.use_espeak = use_espeak
        self._check_dependencies()

    def _check_dependencies(self):
        """Check if required TTS software is installed."""
        try:
            if self.use_espeak:
                subprocess.run(['espeak', '--version'], capture_output=True, check=True)
            else:
                subprocess.run(['festival', '--version'], capture_output=True, check=True)
        except (subprocess.CalledProcessError, FileNotFoundError) as e:
            print(f"Warning: TTS software not found. Install with:")
            if self.use_espeak:
                print("  sudo apt-get install espeak")
            else:
                print("  sudo apt-get install festival")
            print(f"Error: {e}")

    def synthesize_arpabet(self, arpabet_phonemes: str, output_path: Optional[str] = None) -> str:
        """
        Convert ARPABET phonemes to speech audio.

        Args:
            arpabet_phonemes: Space-separated ARPABET phonemes (e.g., "HH AH L OW")
            output_path: Path to save audio file. If None, creates temp file.

        Returns:
            Path to generated audio file
        """
        if output_path is None:
            temp_file = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
            output_path = temp_file.name
            temp_file.close()

        # Convert ARPABET to eSpeak phonemes
        espeak_phonemes = self._arpabet_to_espeak(arpabet_phonemes)

        if self.use_espeak:
            self._synthesize_espeak(espeak_phonemes, output_path)
        else:
            self._synthesize_festival(arpabet_phonemes, output_path)

        return output_path

    def _arpabet_to_espeak(self, arpabet: str) -> str:
        """Convert ARPABET phoneme string to eSpeak format."""
        # Remove stress markers (0, 1, 2) from vowels
        phonemes = re.sub(r'([A-Z]+)[012]', r'\1', arpabet)

        # Split into individual phonemes
        phoneme_list = phonemes.strip().split()

        # Convert each phoneme
        espeak_list = []
        for phoneme in phoneme_list:
            espeak_phoneme = self.ARPABET_TO_ESPEAK.get(phoneme, phoneme.lower())
            espeak_list.append(espeak_phoneme)

        # Join with appropriate separators
        return ''.join(espeak_list)

    def _synthesize_espeak(self, phonemes: str, output_path: str):
        """Synthesize using eSpeak."""
        try:
            # eSpeak command: use IPA input mode
            cmd = [
                'espeak',
                '-w', output_path,  # Write to WAV file
                '-v', 'en-us',      # US English voice
                '--ipa',            # IPA input mode
                phonemes
            ]
            subprocess.run(cmd, check=True, capture_output=True)
        except subprocess.CalledProcessError as e:
            # Fallback: try text-to-speech if phoneme synthesis fails
            print(f"Phoneme synthesis failed, falling back to text mode: {e}")
            self._synthesize_espeak_text(phonemes, output_path)

    def _synthesize_espeak_text(self, text: str, output_path: str):
        """Fallback: synthesize using text input."""
        cmd = [
            'espeak',
            '-w', output_path,
            '-v', 'en-us',
            text
        ]
        subprocess.run(cmd, check=True, capture_output=True)

    def _synthesize_festival(self, arpabet: str, output_path: str):
        """Synthesize using Festival (alternative TTS)."""
        # Festival doesn't directly support ARPABET, so we'll use text fallback
        # In a production system, you'd implement proper phoneme conversion
        text = f"phonemes {arpabet}"

        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write(f'(SayText "{text}")')
            script_path = f.name

        try:
            cmd = ['festival', '--batch', script_path]
            subprocess.run(cmd, check=True, capture_output=True)
        finally:
            Path(script_path).unlink(missing_ok=True)

    def synthesize_from_parsed(self, phonetics_list: list, output_path: Optional[str] = None) -> str:
        """
        Synthesize from parsed phonetics output.

        Args:
            phonetics_list: List of dicts with 'word' and 'phonemes' keys
            output_path: Path to save audio file

        Returns:
            Path to generated audio file
        """
        if not phonetics_list:
            raise ValueError("Empty phonetics list")

        # Combine all phonemes
        all_phonemes = []
        for item in phonetics_list:
            all_phonemes.append(item['phonemes'])

        # Join with small pause between words
        combined = ' '.join(all_phonemes)

        return self.synthesize_arpabet(combined, output_path)


def test_synthesizer():
    """Test the phonetics synthesizer."""
    import os

    print("Testing Phonetics Synthesizer")
    print("=" * 60)

    synthesizer = PhoneticsSynthesizer()

    # Test 1: Simple word "HELLO"
    print("\nTest 1: Synthesizing 'HELLO' (HH AH L OW)")
    output1 = synthesizer.synthesize_arpabet("HH AH L OW", "/tmp/hello.wav")
    print(f"Generated: {output1}")
    print(f"File size: {os.path.getsize(output1)} bytes")

    # Test 2: Multiple words
    print("\nTest 2: Synthesizing phrase")
    phonetics_list = [
        {'word': 'HELLO', 'phonemes': 'HH AH L OW'},
        {'word': 'WORLD', 'phonemes': 'W ER L D'}
    ]
    output2 = synthesizer.synthesize_from_parsed(phonetics_list, "/tmp/hello_world.wav")
    print(f"Generated: {output2}")
    print(f"File size: {os.path.getsize(output2)} bytes")

    print("\n" + "=" * 60)
    print("Test complete. Play files with:")
    print(f"  aplay {output1}")
    print(f"  aplay {output2}")


if __name__ == "__main__":
    test_synthesizer()
