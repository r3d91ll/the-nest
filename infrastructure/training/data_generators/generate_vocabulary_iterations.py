#!/usr/bin/env python3
"""
Generate Level 3 vocabulary iteration files from Wiktionary data.

Strategy:
- Extract English words from Wiktionary with syllabification + IPA + definition
- Generate 5,000 iteration files (Level 3)
- Each file: 50 unique words with format: word | syllabification | IPA | definition | example
- Target: ~10KB per file (50 words × 200 bytes each)
"""

import re
import bz2
import xml.etree.ElementTree as ET
from pathlib import Path
import json
import random

WIKTIONARY_XML = Path("/home/todd/olympus/models/BDH/training-datasets/wiktionary/enwiktionary-latest-pages-articles.xml.bz2")
OUTPUT_DIR = Path(__file__).parent / "vocabulary_iterations"
CACHE_FILE = Path(__file__).parent / "wiktionary_cache.json"

def parse_wiktionary_page(title, text):
    """Extract data from a Wiktionary page."""
    if '==English==' not in text:
        return None

    # Extract English section
    english_match = re.search(r'==English==(.*?)(?:^==[^=]|$)', text, re.MULTILINE | re.DOTALL)
    if not english_match:
        return None

    english_section = english_match.group(1)

    entry = {
        'word': title.lower(),
        'syllabification': None,
        'ipa': None,
        'definition': None,
        'example': None
    }

    # Extract syllabification: {{hyphenation|en|syl|la|ble}}
    syllable_match = re.search(r'\{\{hyphenation\|en\|(.*?)\}\}', english_section)
    if syllable_match:
        syllables = syllable_match.group(1).split('|')
        entry['syllabification'] = '·'.join(syllables)
    else:
        # Fallback: use word itself
        entry['syllabification'] = title.lower()

    # Extract IPA: {{IPA|en|/ˌsɪl.ə.bl/}}
    ipa_match = re.search(r'\{\{IPA\|en\|/([^/}]+)/', english_section)
    if ipa_match:
        entry['ipa'] = f"/{ipa_match.group(1)}/"
    else:
        entry['ipa'] = "/-/"  # Placeholder

    # Extract first definition (lines starting with #)
    def_match = re.search(r'^#\s*([^#*:\[\n][^\n]{10,150})', english_section, re.MULTILINE)
    if def_match:
        definition = def_match.group(1).strip()
        # Clean up wiki markup
        definition = re.sub(r'\{\{[^}]+\}\}', '', definition)
        definition = re.sub(r'\[\[([^\]|]+)(?:\|[^\]]+)?\]\]', r'\1', definition)
        definition = definition.strip()[:100]  # Limit length
        entry['definition'] = definition
    else:
        entry['definition'] = "no definition available"

    # Extract example usage (lines starting with #:)
    example_match = re.search(r'^#:\s*([^\n]{10,100})', english_section, re.MULTILINE)
    if example_match:
        example = example_match.group(1).strip()
        # Clean up wiki markup
        example = re.sub(r'\{\{[^}]+\}\}', '', example)
        example = re.sub(r'\[\[([^\]|]+)(?:\|[^\]]+)?\]\]', r'\1', example)
        example = re.sub(r"'''([^']+)'''", r'\1', example)  # Remove bold
        entry['example'] = example.strip()[:80]
    else:
        # Generate simple example
        entry['example'] = f"Example with {title.lower()}"

    return entry

def extract_wiktionary_vocabulary(max_words=None):
    """Extract vocabulary from Wiktionary XML."""
    if CACHE_FILE.exists():
        print(f"Loading cached vocabulary from {CACHE_FILE}...")
        with open(CACHE_FILE, 'r', encoding='utf-8') as f:
            vocab = json.load(f)
        print(f"  ✓ Loaded {len(vocab):,} cached entries")
        return vocab

    print(f"Extracting vocabulary from {WIKTIONARY_XML}...")
    print("(This will take 30-60 minutes...)")

    vocab = {}
    page_count = 0
    extracted = 0

    with bz2.open(WIKTIONARY_XML, 'rt', encoding='utf-8') as f:
        context = ET.iterparse(f, events=('start', 'end'))
        context = iter(context)
        event, root = next(context)

        for event, elem in context:
            if event == 'end' and elem.tag.endswith('page'):
                page_count += 1

                # Check namespace (0 = main articles, others = meta pages)
                ns_elem = elem.find('.//{http://www.mediawiki.org/xml/export-0.11/}ns')
                if ns_elem is not None and ns_elem.text != '0':
                    elem.clear()
                    continue

                title_elem = elem.find('.//{http://www.mediawiki.org/xml/export-0.11/}title')
                text_elem = elem.find('.//{http://www.mediawiki.org/xml/export-0.11/}text')

                if title_elem is not None and text_elem is not None:
                    title = title_elem.text
                    text = text_elem.text or ''

                    # Skip non-words
                    if not title or ':' in title or '/' in title or len(title) < 2:
                        elem.clear()
                        continue

                    # Skip if not lowercase alpha
                    if not title.islower() or not title.isalpha():
                        elem.clear()
                        continue

                    entry = parse_wiktionary_page(title, text)
                    if entry and entry['definition'] != "no definition available":
                        vocab[entry['word']] = entry
                        extracted += 1

                        if extracted % 5000 == 0:
                            print(f"  Processed {page_count:,} pages, extracted {extracted:,} entries...")

                        if max_words and extracted >= max_words:
                            break

                elem.clear()
                root.clear()

    print(f"\n✓ Extracted {len(vocab):,} English words")

    # Cache for future use
    print(f"Caching to {CACHE_FILE}...")
    with open(CACHE_FILE, 'w', encoding='utf-8') as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)
    print("  ✓ Cached")

    return vocab

def format_vocabulary_entry(entry):
    """Format a vocabulary entry for training."""
    return f"{entry['word']} | {entry['syllabification']} | {entry['ipa']} | {entry['definition']} | {entry['example']}"

def generate_iteration_files(vocab, num_iterations=5000, words_per_iter=50):
    """Generate vocabulary iteration files."""
    OUTPUT_DIR.mkdir(exist_ok=True)

    print(f"\nGenerating {num_iterations} iteration files...")
    print(f"  {words_per_iter} words per iteration")

    # Convert vocab dict to list
    vocab_list = list(vocab.values())

    # Check if we have any vocabulary
    if len(vocab_list) == 0:
        print(f"  ERROR: No vocabulary extracted! Cannot generate iteration files.")
        print(f"  The Wiktionary XML may be corrupted or the parser needs adjustment.")
        return

    if len(vocab_list) < words_per_iter * num_iterations:
        print(f"  ⚠ Only {len(vocab_list)} words available, will cycle through them")

    random.seed(42)  # Reproducible
    random.shuffle(vocab_list)

    for i in range(num_iterations):
        # Select 50 unique words for this iteration
        start_idx = (i * words_per_iter) % len(vocab_list)

        selected_words = []
        for j in range(words_per_iter):
            idx = (start_idx + j) % len(vocab_list)
            selected_words.append(vocab_list[idx])

        # Format entries
        lines = [format_vocabulary_entry(entry) for entry in selected_words]
        content = "\n".join(lines) + "\n"

        # Save file
        filepath = OUTPUT_DIR / f"iteration_{i:05d}.txt"
        filepath.write_text(content, encoding='utf-8')

        if (i + 1) % 1000 == 0:
            print(f"  Generated {i + 1:,} / {num_iterations:,} files")

    print(f"\n✓ Generated {num_iterations} vocabulary files")
    print(f"  Location: {OUTPUT_DIR}/")

    # Sample stats
    sample = OUTPUT_DIR / "iteration_00000.txt"
    size = sample.stat().st_size
    print(f"  Sample size: {size:,} bytes (~{size/1024:.1f}KB)")

def main():
    print("=" * 70)
    print("Level 3 Vocabulary Generation")
    print("=" * 70)

    # Extract or load vocabulary
    vocab = extract_wiktionary_vocabulary()

    # Generate iteration files
    generate_iteration_files(vocab, num_iterations=5000, words_per_iter=50)

    print("\n" + "=" * 70)
    print("✓ Complete")
    print("=" * 70)

if __name__ == "__main__":
    main()
