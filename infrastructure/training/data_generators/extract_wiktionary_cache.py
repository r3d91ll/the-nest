#!/usr/bin/env python3
"""
Extract vocabulary from Wiktionary and cache it.

This script ONLY creates wiktionary_cache.json for use by other generators.
It does NOT generate iteration files.
"""

import re
import bz2
import xml.etree.ElementTree as ET
from pathlib import Path
import json

WIKTIONARY_XML = Path("/home/todd/olympus/models/BDH/training-datasets/wiktionary/enwiktionary-latest-pages-articles.xml.bz2")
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

def extract_wiktionary_vocabulary():
    """Extract vocabulary from Wiktionary XML."""
    if CACHE_FILE.exists():
        print(f"✓ Cache already exists: {CACHE_FILE}")
        with open(CACHE_FILE, 'r', encoding='utf-8') as f:
            vocab = json.load(f)
        print(f"  Contains {len(vocab):,} entries")
        return vocab

    if not WIKTIONARY_XML.exists():
        print(f"ERROR: Wiktionary XML not found: {WIKTIONARY_XML}")
        return {}

    print(f"Extracting vocabulary from {WIKTIONARY_XML}...")
    print("(This will take 30-60 minutes...)")
    print()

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

                    # Skip non-words (colons indicate meta pages, slashes indicate subpages)
                    if not title or ':' in title or '/' in title or len(title) < 2:
                        elem.clear()
                        continue

                    # Skip if not alpha (but allow uppercase/mixed case)
                    if not title.isalpha():
                        elem.clear()
                        continue

                    entry = parse_wiktionary_page(title, text)
                    if entry and entry['definition'] != "no definition available":
                        vocab[entry['word']] = entry
                        extracted += 1

                        if extracted % 5000 == 0:
                            print(f"  Processed {page_count:,} pages, extracted {extracted:,} entries...")

                elem.clear()
                root.clear()

    print(f"\n✓ Extracted {len(vocab):,} English words")

    # Cache for future use
    print(f"Caching to {CACHE_FILE}...")
    with open(CACHE_FILE, 'w', encoding='utf-8') as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)
    print("  ✓ Cached")
    print()

    return vocab

def main():
    print("=" * 70)
    print("Wiktionary Vocabulary Cache Extraction")
    print("=" * 70)
    print()

    vocab = extract_wiktionary_vocabulary()

    if vocab:
        print("=" * 70)
        print(f"✓ Complete: {len(vocab):,} vocabulary entries cached")
        print("=" * 70)
        print()
        print("This cache will be used by:")
        print("  - generate_phase2_content.py (Phase 2 language)")
        print("  - generate_phase3_language.py (Phase 3 language)")
        print("  - generate_phase4_5_language.py (Phase 4-5 language)")
    else:
        print("=" * 70)
        print("ERROR: No vocabulary extracted")
        print("=" * 70)

if __name__ == "__main__":
    main()
