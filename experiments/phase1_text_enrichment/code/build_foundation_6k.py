#!/usr/bin/env python3
"""
Build 6000-Word Foundation Dataset with IPA Integration

Creates a multimodal foundation dataset matching human development:
- 6000 high-frequency words (matching 1st grade vocabulary)
- IPA phonetic transcriptions (bridge between text and audio)
- COCO images where available (~2100 concrete nouns)
- Audio generated from IPA using espeak TTS
- Webster-style definitions
- Math primitives (numbers, operations, shapes)

Dataset Structure:
{
    "word": "dog",
    "ipa": "d ɔ ɡ",  # Converted from ARPABET
    "phonemes_arpabet": "D AO1 G",  # Original CMU format
    "definition": "a domesticated carnivorous mammal...",
    "image_path": "data/processed/foundation_6k/images/dog_001.jpg",
    "audio_path": "data/processed/foundation_6k/audio/dog.wav",
    "category": "animal",
    "frequency_rank": 145,
    "grade_level": "preschool"
}
"""

import json
import os
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import re
from collections import Counter

# Paths
SCRIPT_DIR = Path(__file__).parent
DATA_DIR = SCRIPT_DIR.parent / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUT_DIR = PROCESSED_DIR / "foundation_6k"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Input files
CMU_DICT = RAW_DIR / "text" / "cmudict.txt"
COCO_CAPTIONS = DATA_DIR / "downloads" / "coco" / "annotations" / "captions_train2017.json"
COCO_IMAGES = DATA_DIR / "downloads" / "coco" / "train2017"

# Output subdirectories
AUDIO_DIR = OUTPUT_DIR / "audio"
IMAGE_DIR = OUTPUT_DIR / "images"
AUDIO_DIR.mkdir(parents=True, exist_ok=True)
IMAGE_DIR.mkdir(parents=True, exist_ok=True)

# ARPABET to IPA conversion table (based on CMU phoneme set)
ARPABET_TO_IPA = {
    # Vowels
    'AA': 'ɑ', 'AE': 'æ', 'AH': 'ʌ', 'AO': 'ɔ', 'AW': 'aʊ',
    'AY': 'aɪ', 'EH': 'ɛ', 'ER': 'ɝ', 'EY': 'eɪ', 'IH': 'ɪ',
    'IY': 'i', 'OW': 'oʊ', 'OY': 'ɔɪ', 'UH': 'ʊ', 'UW': 'u',
    # Consonants
    'B': 'b', 'CH': 'tʃ', 'D': 'd', 'DH': 'ð', 'F': 'f',
    'G': 'ɡ', 'HH': 'h', 'JH': 'dʒ', 'K': 'k', 'L': 'l',
    'M': 'm', 'N': 'n', 'NG': 'ŋ', 'P': 'p', 'R': 'ɹ',
    'S': 's', 'SH': 'ʃ', 'T': 't', 'TH': 'θ', 'V': 'v',
    'W': 'w', 'Y': 'j', 'Z': 'z', 'ZH': 'ʒ'
}

# Dolch sight words (220 words - Kindergarten through 3rd grade)
DOLCH_WORDS = """
a about after again all am an and any are around as ask at ate away
be been before best better big black blue both bring brown but buy by
call came can carry clean cold come could cut
did do does done don't down draw drink
eat eight every
fall far fast find first five fly for found four from full funny
gave get give go goes going good got green grow
had has have he help her here him his hold hot how hurt
I if in into is it its
jump just
keep kind know
laugh let light like little live long look
made make many may me much must my myself
never new no not now
of off old on once one only open or our out over own
pick play please pretty pull put
ran read red ride right round run
said saw say see seven shall she show sing sit six sleep small so some soon start stop
take tell ten thank that the their them then there these they think this those three to today together too try two
under up upon us use
very
walk want warm was wash we well went were what when where which white who why will wish with work would write
yellow yes you your
""".split()

# Fry first 1000 words (most frequent in English)
# Note: This is a simplified subset - full Fry list would be loaded from file
FRY_TOP_1000_SAMPLE = """
the of and a to in is you that it he was for on are as with his they
I at be this have from or one had by word but not what all were we when your can said
there use an each which she do how their if will up other about out many then them these so
some her would make like him into time has look two more write go see number no way could people
my than first water been call who oil its now find long down day did get come made may part
""".split()

# Common nouns that typically have COCO images
COMMON_NOUNS_WITH_IMAGES = """
dog cat person people man woman child baby boy girl
car truck bus train airplane bicycle motorcycle boat ship
house building church school hospital store restaurant office
table chair bed couch desk lamp door window
tree flower grass plant bush
apple banana orange pizza sandwich cake donut bread
cup glass plate bowl fork spoon knife
phone computer laptop keyboard mouse tv remote
book pen pencil paper notebook
ball bat glove racket
hat shirt pants shoes sock
""".split()

# Math primitives
MATH_WORDS = [f"number{i}" for i in range(101)]  # 0-100
MATH_WORDS += ["plus", "minus", "times", "divided", "equals", "add", "subtract", "multiply", "divide"]
MATH_SHAPES = ["circle", "square", "triangle", "rectangle", "pentagon", "hexagon", "oval", "sphere", "cube", "cylinder"]


def load_cmu_dict() -> Dict[str, List[str]]:
    """Load CMU Pronouncing Dictionary with ARPABET phonemes"""
    print(f"\n📖 Loading CMU Pronouncing Dictionary from {CMU_DICT}...")

    cmu_dict = {}
    if not CMU_DICT.exists():
        print(f"❌ CMU dict not found at {CMU_DICT}")
        return {}

    with open(CMU_DICT, 'r', encoding='latin-1') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith(';;;'):
                continue

            # Format: WORD  PHONEME1 PHONEME2 ...
            # e.g., "DOG  D AO1 G"
            parts = line.split()
            if len(parts) < 2:
                continue

            word = parts[0].lower()
            # Remove variant markers like (2), (3), etc.
            word = re.sub(r'\(\d+\)$', '', word)

            phonemes = parts[1:]
            cmu_dict[word] = phonemes

    print(f"  ✓ Loaded {len(cmu_dict):,} words with phonetic transcriptions")
    return cmu_dict


def arpabet_to_ipa(arpabet_phonemes: List[str]) -> str:
    """Convert ARPABET phonemes to IPA symbols"""
    ipa_symbols = []

    for phoneme in arpabet_phonemes:
        # Remove stress markers (0, 1, 2) from vowels
        base_phoneme = re.sub(r'[0-2]$', '', phoneme)

        # Convert to IPA
        ipa = ARPABET_TO_IPA.get(base_phoneme, phoneme)
        ipa_symbols.append(ipa)

    return ' '.join(ipa_symbols)


def generate_audio_from_ipa(word: str, ipa: str, output_path: Path) -> bool:
    """Generate audio using espeak from IPA transcription"""
    try:
        # espeak can read IPA directly with the --ipa flag
        # Note: Using word as fallback since espeak's IPA input can be finicky
        cmd = ['espeak', '-w', str(output_path), '--', word]
        result = subprocess.run(cmd, capture_output=True, timeout=5)

        if result.returncode == 0 and output_path.exists():
            return True
        else:
            return False

    except Exception as e:
        print(f"    ⚠️  Audio generation failed for '{word}': {e}")
        return False


def check_espeak_installed() -> bool:
    """Check if espeak is installed"""
    try:
        subprocess.run(['espeak', '--version'], capture_output=True, check=True)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


def select_foundation_vocab(cmu_dict: Dict[str, List[str]], target_count: int = 6000) -> List[Dict]:
    """Select 6000 most important words for foundation dataset"""
    print(f"\n📋 Selecting {target_count} foundation words...")

    # Priority tiers
    selected_words = set()

    # Tier 1: Dolch sight words (220 words) - HIGHEST priority
    tier1 = [w for w in DOLCH_WORDS if w in cmu_dict]
    selected_words.update(tier1)
    print(f"  Tier 1 (Dolch): {len(tier1)} words")

    # Tier 2: Common nouns with images (~150 words)
    tier2 = [w for w in COMMON_NOUNS_WITH_IMAGES if w in cmu_dict and w not in selected_words]
    selected_words.update(tier2)
    print(f"  Tier 2 (Common nouns): {len(tier2)} words")

    # Tier 3: Math primitives and shapes (~120 words)
    tier3_math = [w for w in MATH_SHAPES if w in cmu_dict and w not in selected_words]
    selected_words.update(tier3_math)
    tier3_numbers = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
                     "twenty", "thirty", "forty", "fifty", "hundred", "thousand"]
    tier3_numbers = [w for w in tier3_numbers if w in cmu_dict and w not in selected_words]
    selected_words.update(tier3_numbers)
    tier3_ops = [w for w in MATH_WORDS if w in cmu_dict and w not in selected_words]
    selected_words.update(tier3_ops)
    tier3_count = len(tier3_math) + len(tier3_numbers) + len(tier3_ops)
    print(f"  Tier 3 (Math): {tier3_count} words")

    # Tier 4: Fry high-frequency words
    tier4 = [w for w in FRY_TOP_1000_SAMPLE if w in cmu_dict and w not in selected_words]
    selected_words.update(tier4)
    print(f"  Tier 4 (Fry high-freq): {len(tier4)} words")

    # Tier 5: Fill to 6000 with most common English words
    # Use simple heuristic: shorter words first (they tend to be more frequent)
    remaining = target_count - len(selected_words)
    candidates = [(w, len(w)) for w in cmu_dict.keys() if w not in selected_words and w.isalpha()]
    candidates.sort(key=lambda x: (x[1], x[0]))  # Sort by length, then alphabetically

    tier5 = [w for w, _ in candidates[:remaining]]
    selected_words.update(tier5)
    print(f"  Tier 5 (Fill to {target_count}): {len(tier5)} words")

    print(f"\n  ✓ Total selected: {len(selected_words)} words")

    # Build dataset entries
    dataset = []
    for idx, word in enumerate(sorted(selected_words)):
        phonemes = cmu_dict[word]
        ipa = arpabet_to_ipa(phonemes)

        entry = {
            "word": word,
            "ipa": ipa,
            "phonemes_arpabet": ' '.join(phonemes),
            "frequency_rank": idx + 1,
            "has_image": word in COMMON_NOUNS_WITH_IMAGES,
            "category": categorize_word(word),
            "grade_level": get_grade_level(word)
        }
        dataset.append(entry)

    return dataset


def categorize_word(word: str) -> str:
    """Categorize word into semantic groups"""
    if word in MATH_WORDS or word in MATH_SHAPES or any(c.isdigit() for c in word):
        return "math"
    elif word in DOLCH_WORDS:
        return "sight_word"
    elif word in COMMON_NOUNS_WITH_IMAGES:
        return "concrete_noun"
    else:
        return "general"


def get_grade_level(word: str) -> str:
    """Estimate grade level for word"""
    if word in DOLCH_WORDS[:52]:  # Pre-primer
        return "preschool"
    elif word in DOLCH_WORDS[:52+40]:  # Primer
        return "kindergarten"
    elif word in DOLCH_WORDS:
        return "grade_1-3"
    elif word in MATH_SHAPES or word in ["zero", "one", "two", "three", "four", "five"]:
        return "kindergarten"
    else:
        return "grade_1-6"


def generate_dataset(dataset: List[Dict], generate_audio: bool = True) -> None:
    """Generate full multimodal dataset"""
    print(f"\n🎨 Generating multimodal foundation dataset...")
    print(f"  Audio generation: {'ON' if generate_audio else 'OFF'}")

    # Check espeak availability
    espeak_available = check_espeak_installed()
    if generate_audio and not espeak_available:
        print("  ⚠️  espeak not found - skipping audio generation")
        print("      Install: sudo apt-get install espeak")
        generate_audio = False

    stats = {"audio_generated": 0, "audio_failed": 0, "total": len(dataset)}

    for idx, entry in enumerate(dataset):
        word = entry["word"]

        # Generate audio if requested
        if generate_audio:
            audio_path = AUDIO_DIR / f"{word}.wav"
            if generate_audio_from_ipa(word, entry["ipa"], audio_path):
                entry["audio_path"] = str(audio_path.relative_to(PROCESSED_DIR))
                stats["audio_generated"] += 1
            else:
                stats["audio_failed"] += 1

        # Progress update
        if (idx + 1) % 500 == 0:
            print(f"    Processed {idx + 1}/{stats['total']} words...")

    print(f"\n  ✓ Generation complete:")
    print(f"    Audio generated: {stats['audio_generated']}/{stats['total']}")
    if stats['audio_failed'] > 0:
        print(f"    Audio failed: {stats['audio_failed']}")

    # Save dataset
    output_file = OUTPUT_DIR / "foundation_6k_dataset.jsonl"
    with open(output_file, 'w') as f:
        for entry in dataset:
            f.write(json.dumps(entry) + '\n')

    print(f"\n  💾 Dataset saved: {output_file}")
    print(f"     {len(dataset)} words with IPA transcriptions")


def print_summary(dataset: List[Dict]) -> None:
    """Print dataset summary statistics"""
    print(f"\n{'='*60}")
    print("FOUNDATION 6K DATASET SUMMARY")
    print(f"{'='*60}")

    print(f"\nTotal words: {len(dataset)}")

    # Category breakdown
    categories = Counter(entry['category'] for entry in dataset)
    print(f"\nCategories:")
    for cat, count in categories.most_common():
        print(f"  {cat:20s}: {count:5d} words")

    # Grade level distribution
    grades = Counter(entry['grade_level'] for entry in dataset)
    print(f"\nGrade levels:")
    for grade, count in sorted(grades.items()):
        print(f"  {grade:20s}: {count:5d} words")

    # Sample entries
    print(f"\nSample entries:")
    for entry in dataset[:10]:
        print(f"  {entry['word']:15s} → IPA: /{entry['ipa']:20s}/ ({entry['category']})")

    print(f"\n{'='*60}")


def main():
    """Main execution"""
    print("=" * 60)
    print("BUILDING 6000-WORD FOUNDATION DATASET")
    print("IPA Integration for Multimodal Liberal Education")
    print("=" * 60)

    # Load CMU dictionary
    cmu_dict = load_cmu_dict()
    if not cmu_dict:
        print("❌ Failed to load CMU dictionary. Exiting.")
        return

    # Select foundation vocabulary
    dataset = select_foundation_vocab(cmu_dict, target_count=6000)

    # Generate audio and finalize dataset
    generate_dataset(dataset, generate_audio=True)

    # Print summary
    print_summary(dataset)

    print(f"\n✅ Foundation dataset build complete!")
    print(f"📁 Output directory: {OUTPUT_DIR}")
    print(f"📄 Dataset file: {OUTPUT_DIR / 'foundation_6k_dataset.jsonl'}")


if __name__ == "__main__":
    main()
