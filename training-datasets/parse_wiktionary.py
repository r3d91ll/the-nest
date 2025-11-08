#!/usr/bin/env python3
"""
Parse Wiktionary dump and extract English entries with:
- Syllabification
- IPA pronunciation
- Definitions
- Part of speech
"""

import re
import bz2
import xml.etree.ElementTree as ET
from pathlib import Path
import json

def parse_wiktionary_page(title, text):
    """Extract data from a Wiktionary page."""
    # Only process if it's an English section
    if '==English==' not in text:
        return None
    
    # Extract English section
    english_match = re.search(r'==English==(.*?)(?:^==[^=]|$)', text, re.MULTILINE | re.DOTALL)
    if not english_match:
        return None
    
    english_section = english_match.group(1)
    
    entry = {
        'word': title,
        'syllabification': None,
        'ipa': [],
        'definitions': [],
        'pos': []
    }
    
    # Extract syllabification: {{hyphenation|en|syl|la|bi|fi|ca|tion}}
    syllable_match = re.search(r'\{\{hyphenation\|en\|(.*?)\}\}', english_section)
    if syllable_match:
        syllables = syllable_match.group(1).split('|')
        entry['syllabification'] = '-'.join(syllables)
    
    # Extract IPA: {{IPA|en|/ˌsɪl.ə.bɪ.fɪˈkeɪ.ʃən/}}
    ipa_matches = re.findall(r'\{\{IPA\|en\|([^}]+)\}\}', english_section)
    for match in ipa_matches:
        # Clean up IPA notation
        ipas = re.findall(r'/([^/]+)/', match)
        entry['ipa'].extend(ipas)
    
    # Extract part of speech (headers like ===Noun===, ===Verb===)
    pos_matches = re.findall(r'===([A-Z][a-z]+)===', english_section)
    entry['pos'] = list(set(pos_matches))  # Unique POS
    
    # Extract definitions (lines starting with #)
    def_matches = re.findall(r'^#\s*([^#\n][^\n]{10,200})', english_section, re.MULTILINE)
    entry['definitions'] = [d.strip() for d in def_matches[:3]]  # Take first 3
    
    # Only return if we have useful data
    if entry['syllabification'] or entry['ipa'] or entry['definitions']:
        return entry
    
    return None

def extract_english_entries(xml_path, output_json):
    """Parse Wiktionary XML and extract English entries."""
    print(f"Parsing {xml_path}...")
    
    # Open compressed XML
    with bz2.open(xml_path, 'rt', encoding='utf-8') as f:
        context = ET.iterparse(f, events=('start', 'end'))
        context = iter(context)
        event, root = next(context)
        
        entries = []
        page_count = 0
        extracted = 0
        
        for event, elem in context:
            if event == 'end' and elem.tag.endswith('page'):
                page_count += 1
                
                # Get title and text
                title_elem = elem.find('.//{http://www.mediawiki.org/xml/export-0.11/}title')
                text_elem = elem.find('.//{http://www.mediawiki.org/xml/export-0.11/}text')
                
                if title_elem is not None and text_elem is not None:
                    title = title_elem.text
                    text = text_elem.text or ''
                    
                    # Skip if not a regular word (contains :, /, etc.)
                    if ':' in title or '/' in title:
                        elem.clear()
                        continue
                    
                    entry = parse_wiktionary_page(title, text)
                    if entry:
                        entries.append(entry)
                        extracted += 1
                        
                        if extracted % 1000 == 0:
                            print(f"  Processed {page_count:,} pages, extracted {extracted:,} English entries...")
                
                # Clear element to save memory
                elem.clear()
                root.clear()
    
    print(f"\nTotal: {page_count:,} pages, {extracted:,} English entries")
    
    # Save to JSON
    print(f"Saving to {output_json}...")
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(entries, f, ensure_ascii=False, indent=2)
    
    print(f"✓ Saved {len(entries):,} entries to {output_json}")
    return entries

if __name__ == '__main__':
    xml_path = Path('wiktionary/enwiktionary-latest-pages-articles.xml.bz2')
    output_json = Path('training-datasets/wiktionary_english.json')
    
    extract_english_entries(xml_path, output_json)
