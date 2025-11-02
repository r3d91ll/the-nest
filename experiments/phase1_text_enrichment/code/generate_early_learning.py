#!/usr/bin/env python3
"""
Early Learning Materials Generator (Preschool → Elementary)

Generates foundational curriculum materials:
- Level 0 (Preschool): Image + Audio only
- Level 1 (Kindergarten): Add text - alphabet, phonics, sight words
- Level 2 (Elementary): Basic reasoning - front-load ARC, physics, math
"""

import json
import os
import sys
import subprocess
from pathlib import Path
from typing import Dict, List
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "early_learning"
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)


class ImageEncoder:
    """Encode images to 28×28 ASCII grids"""
    def __init__(self, size=(28, 28)):
        self.size = size

    def encode(self, img_array: np.ndarray) -> str:
        """Convert image to quantized 0-9 grid"""
        if img_array.shape != self.size:
            from PIL import Image
            img = Image.fromarray(img_array).resize(self.size)
            img_array = np.array(img)

        if len(img_array.shape) == 3:
            img_array = np.mean(img_array, axis=2)  # Grayscale

        quantized = (img_array // 26).astype(np.uint8)
        quantized = np.clip(quantized, 0, 9)

        lines = []
        for row in quantized:
            lines.append(''.join(str(val) for val in row))

        return '\n'.join(lines)


class TTSGenerator:
    """Generate speech audio using espeak"""
    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.output_dir.mkdir(exist_ok=True, parents=True)

    def generate(self, text: str, output_file: Path, phoneme: bool = False) -> bool:
        """Generate TTS audio"""
        try:
            args = ['espeak', '-w', str(output_file), '-s', '150']
            if phoneme:
                args.extend(['-x'])  # Output phonemes
            args.append(text)

            subprocess.run(args, check=True, capture_output=True)
            return output_file.exists()
        except Exception as e:
            print(f"  ✗ TTS failed for '{text}': {e}")
            return False


class LetterImageGenerator:
    """Generate letter images"""
    def __init__(self, size=(28, 28)):
        self.size = size
        # Try to load a font, fall back to default
        try:
            self.font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
        except:
            self.font = ImageFont.load_default()

    def generate_letter(self, letter: str) -> np.ndarray:
        """Generate image of letter"""
        img = Image.new('L', self.size, color=255)  # White background
        draw = ImageDraw.Draw(img)

        # Center the letter
        bbox = draw.textbbox((0, 0), letter, font=self.font)
        w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        x = (self.size[0] - w) // 2
        y = (self.size[1] - h) // 2

        draw.text((x, y), letter, fill=0, font=self.font)  # Black text

        return np.array(img)


class PreschoolGenerator:
    """Generate Level 0: Preschool materials (Image + Audio ONLY)"""

    def __init__(self, output_dir: Path):
        self.output_dir = output_dir / "level_0_preschool"
        self.output_dir.mkdir(exist_ok=True, parents=True)

        self.tts = TTSGenerator(self.output_dir / "audio")
        self.img_encoder = ImageEncoder()

        # Basic objects with sounds
        self.objects = {
            'animals': [
                ('dog', 'bark'),
                ('cat', 'meow'),
                ('cow', 'moo'),
                ('bird', 'chirp'),
                ('rooster', 'crow')
            ],
            'vehicles': [
                ('car', 'vroom'),
                ('train', 'choo-choo'),
                ('airplane', 'whoosh')
            ],
            'nature': [
                ('water', 'splash'),
                ('wind', 'whoosh'),
                ('rain', 'pitter-patter')
            ]
        }

    def generate_samples(self, num_samples: int = 100) -> List[str]:
        """Generate preschool Image+Audio samples (NO TEXT)"""
        print("\n🎨 Generating Level 0: Preschool (Image + Audio only)")

        samples = []

        for category, items in self.objects.items():
            for obj, sound in tqdm(items, desc=f"  {category}"):
                # Generate spoken name
                name_audio = self.output_dir / "audio" / f"{obj}_name.wav"
                self.tts.generate(obj, name_audio)

                # Generate characteristic sound
                sound_audio = self.output_dir / "audio" / f"{obj}_sound.wav"
                self.tts.generate(sound, sound_audio)

                # For now, placeholder image (would use actual images in production)
                # Create simple text-based placeholder
                sample = f"""[AUDIO_NAME:{obj}]
<phoneme_spectrogram_placeholder>
[/AUDIO_NAME]

[AUDIO_SOUND:{obj}]
<sound_spectrogram_placeholder>
[/AUDIO_SOUND]

[IMAGE:{obj}]
<image_grid_placeholder>
[/IMAGE]

---
"""
                samples.append(sample)

        print(f"✅ Generated {len(samples)} preschool samples (Image + Audio only)")
        return samples


class KindergartenGenerator:
    """Generate Level 1: Kindergarten (introduce TEXT)"""

    ALPHABET = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'

    # Example words for each letter
    EXAMPLE_WORDS = {
        'A': 'apple', 'B': 'ball', 'C': 'cat', 'D': 'dog', 'E': 'elephant',
        'F': 'fish', 'G': 'goat', 'H': 'house', 'I': 'igloo', 'J': 'jump',
        'K': 'kick', 'L': 'lion', 'M': 'moon', 'N': 'nest', 'O': 'orange',
        'P': 'pig', 'Q': 'queen', 'R': 'run', 'S': 'sun', 'T': 'tree',
        'U': 'umbrella', 'V': 'van', 'W': 'water', 'X': 'box', 'Y': 'yellow',
        'Z': 'zebra'
    }

    def __init__(self, output_dir: Path):
        self.output_dir = output_dir / "level_1_kindergarten"
        self.output_dir.mkdir(exist_ok=True, parents=True)

        self.tts = TTSGenerator(self.output_dir / "audio")
        self.letter_gen = LetterImageGenerator()
        self.img_encoder = ImageEncoder()

    def generate_alphabet(self) -> List[str]:
        """Generate alphabet learning samples"""
        print("\n📝 Generating Level 1: Kindergarten - Alphabet + Phonics")

        samples = []

        for letter in tqdm(self.ALPHABET, desc="  Alphabet"):
            # Generate letter image
            letter_img = self.letter_gen.generate_letter(letter)
            letter_grid = self.img_encoder.encode(letter_img)

            # Generate lowercase too
            lower_img = self.letter_gen.generate_letter(letter.lower())
            lower_grid = self.img_encoder.encode(lower_img)

            # Generate phoneme audio (letter sound)
            phoneme_audio = self.output_dir / "audio" / f"letter_{letter.lower()}_sound.wav"
            self.tts.generate(letter, phoneme_audio, phoneme=True)

            # Example word
            word = self.EXAMPLE_WORDS[letter]

            # Generate word audio
            word_audio = self.output_dir / "audio" / f"word_{word}.wav"
            self.tts.generate(word, word_audio)

            # Create sample connecting letter → sound → word
            sample = f"""[IMAGE:letter_{letter.upper()}]
{letter_grid}
[/IMAGE]

[IMAGE:letter_{letter.lower()}]
{lower_grid}
[/IMAGE]

[AUDIO:letter_sound]
<phoneme_spectrogram_placeholder>
[/AUDIO]

[TEXT]
{letter}
[/TEXT]

[TEXT]
{letter.lower()}
[/TEXT]

[AUDIO:word_{word}]
<word_audio_spectrogram_placeholder>
[/AUDIO]

[TEXT]
{word}
[/TEXT]

[IMAGE:{word}]
<word_image_placeholder>
[/IMAGE]

---
"""
            samples.append(sample)

        print(f"✅ Generated {len(samples)} alphabet samples")
        return samples

    def generate_sight_words(self) -> List[str]:
        """Generate Dolch sight word samples"""
        # Dolch Pre-Primer list (most common)
        sight_words = [
            'a', 'and', 'away', 'big', 'blue', 'can', 'come', 'down',
            'find', 'for', 'funny', 'go', 'help', 'here', 'I', 'in',
            'is', 'it', 'jump', 'little', 'look', 'make', 'me', 'my',
            'not', 'one', 'play', 'red', 'run', 'said', 'see', 'the',
            'three', 'to', 'two', 'up', 'we', 'where', 'yellow', 'you'
        ]

        print("\n  Generating sight words...")
        samples = []

        for word in tqdm(sight_words, desc="  Sight words"):
            # Generate word audio
            audio_path = self.output_dir / "audio" / f"sight_{word}.wav"
            self.tts.generate(word, audio_path)

            sample = f"""[TEXT]
{word}
[/TEXT]

[AUDIO:{word}]
<audio_spectrogram_placeholder>
[/AUDIO]

---
"""
            samples.append(sample)

        print(f"✅ Generated {len(samples)} sight word samples")
        return samples


class ElementaryGenerator:
    """Generate Level 2: Elementary (basic reasoning)"""

    def __init__(self, output_dir: Path):
        self.output_dir = output_dir / "level_2_elementary"
        self.output_dir.mkdir(exist_ok=True, parents=True)

    def generate_basic_math(self) -> List[str]:
        """Generate simple math problems"""
        print("\n🔢 Generating Level 2: Elementary - Basic Math")

        samples = []

        # Counting 1-20
        for i in tqdm(range(1, 21), desc="  Counting"):
            sample = f"""[TEXT]
{i}
[/TEXT]

[IMAGE:dots_{i}]
<grid_of_{i}_dots_placeholder>
[/IMAGE]

[AUDIO:number_{i}]
<spoken_number_placeholder>
[/AUDIO]

---
"""
            samples.append(sample)

        # Simple addition (1-10)
        for a in range(1, 6):
            for b in range(1, 6):
                result = a + b
                sample = f"""[TEXT]
{a} + {b} = {result}
[/TEXT]

[IMAGE:addition_{a}_plus_{b}]
<visual_addition_placeholder>
[/IMAGE]

---
"""
                samples.append(sample)

        print(f"✅ Generated {len(samples)} basic math samples")
        return samples

    def generate_basic_physics(self) -> List[str]:
        """Generate basic physics concepts"""
        print("\n  Generating basic physics...")

        concepts = [
            ("gravity", "Things fall down when you drop them"),
            ("push", "When you push something, it moves away from you"),
            ("pull", "When you pull something, it moves toward you"),
            ("balance", "Heavy things tip over, balanced things stay up"),
            ("float", "Light things float on water, heavy things sink")
        ]

        samples = []

        for concept, description in tqdm(concepts, desc="  Physics"):
            sample = f"""[TEXT]
{concept}: {description}
[/TEXT]

[IMAGE:{concept}_demo]
<physics_diagram_placeholder>
[/IMAGE]

---
"""
            samples.append(sample)

        print(f"✅ Generated {len(samples)} basic physics samples")
        return samples


def main():
    print("="*80)
    print("🎓 EARLY LEARNING MATERIALS GENERATOR")
    print("="*80)

    # Level 0: Preschool
    preschool_gen = PreschoolGenerator(OUTPUT_DIR)
    preschool_samples = preschool_gen.generate_samples()

    with open(OUTPUT_DIR / "level_0_preschool_samples.txt", 'w') as f:
        f.write('\n'.join(preschool_samples))

    # Level 1: Kindergarten
    kinder_gen = KindergartenGenerator(OUTPUT_DIR)
    alphabet_samples = kinder_gen.generate_alphabet()
    sight_samples = kinder_gen.generate_sight_words()

    with open(OUTPUT_DIR / "level_1_alphabet_samples.txt", 'w') as f:
        f.write('\n'.join(alphabet_samples))

    with open(OUTPUT_DIR / "level_1_sight_words.txt", 'w') as f:
        f.write('\n'.join(sight_samples))

    # Level 2: Elementary
    elem_gen = ElementaryGenerator(OUTPUT_DIR)
    math_samples = elem_gen.generate_basic_math()
    physics_samples = elem_gen.generate_basic_physics()

    with open(OUTPUT_DIR / "level_2_math_samples.txt", 'w') as f:
        f.write('\n'.join(math_samples))

    with open(OUTPUT_DIR / "level_2_physics_samples.txt", 'w') as f:
        f.write('\n'.join(physics_samples))

    print("\n" + "="*80)
    print("✅ EARLY LEARNING MATERIALS GENERATED")
    print("="*80)
    print(f"📁 Output directory: {OUTPUT_DIR}")
    print(f"\nSummary:")
    print(f"  Level 0 (Preschool):     {len(preschool_samples)} samples")
    print(f"  Level 1 (Kindergarten):  {len(alphabet_samples) + len(sight_samples)} samples")
    print(f"  Level 2 (Elementary):    {len(math_samples) + len(physics_samples)} samples")
    print(f"\nNext: Integrate with ARC dataset and COCO/LibriSpeech for higher levels")

    return 0


if __name__ == '__main__':
    sys.exit(main())
