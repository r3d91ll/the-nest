#!/usr/bin/env python3
"""
Generate Phase 4 and Phase 5 Language content.

Phase 4 (High School - 2,500 iterations):
- Classic literature chunks (4-6KB)
- Advanced vocabulary mixed in
- NO preamble

Phase 5 (College - 3,333 iterations):
- Dense academic texts (8-12KB)
- War and Peace, philosophical works
- NO preamble
"""

import json
import random
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).parent
LITERATURE_DIR = Path("/home/todd/olympus/models/BDH/training-datasets/pedagogies/sources/literature")
PHILOSOPHY_DIR = Path("/home/todd/olympus/models/BDH/training-datasets/pedagogies/sources/philosophy")
SCIENCE_DIR = Path("/home/todd/olympus/models/BDH/training-datasets/pedagogies/sources/science")
WIKTIONARY_CACHE = BASE_DIR / "wiktionary_cache.json"

# Output directories
PHASE4_OUTPUT = BASE_DIR / "phase4_language"
PHASE5_OUTPUT = BASE_DIR / "phase5_language"

# Phase 4: High School - Mix of literature and introductory philosophy
PHASE4_SOURCES = {
    'literature': [
        "1342_Pride_and_Prejudice.txt",        # 735K
        "1661_The_Adventures_of_Sherlock_Holmes.txt",  # 574K
        "345_Dracula.txt",                     # 851K
    ],
    'philosophy': [
        "1232_The_Prince.txt",                 # 282K - Political philosophy
        "2680_Meditations.txt",                # 397K - Stoic philosophy
        "1656_Nicomachean_Ethics.txt",         # 86K - Virtue ethics
    ]
}

# Phase 5: College - Dense philosophy, science, and reasoning
PHASE5_SOURCES = {
    'philosophy': [
        "3300_Leviathan.txt",                  # 2.4M - Political philosophy (Hobbes)
        "1497_The_Republic.txt",               # 1.2M - Justice and governance (Plato)
        "10615_The_Problems_of_Philosophy.txt", # 830K - Epistemology (Russell)
    ],
    'science': [
        "2300_Dialogue_Concerning_the_Two_Chief_World_Systems.txt",  # 1.9M - Galileo
        "2009_The_Origin_of_Species.txt",      # 1.3M - Darwin's evolution
        "1228_The_Expression_of_Emotions_in_Man_and_Animals.txt",    # 929K - Darwin
    ]
}

def load_vocabulary():
    """Load vocabulary from cache for supplementary words."""
    if not WIKTIONARY_CACHE.exists():
        return []

    with open(WIKTIONARY_CACHE, 'r', encoding='utf-8') as f:
        vocab = json.load(f)

    return list(vocab.values())

def format_vocabulary_entry(entry):
    """Format a vocabulary entry."""
    return f"{entry['word']} | {entry['syllabification']} | {entry['ipa']} | {entry['definition']} | {entry['example']}"

def chunk_book(filepath: Path, chunk_size: int = 6000) -> list:
    """
    Chunk a book into segments.

    Args:
        filepath: Path to book text file
        chunk_size: Target chunk size in bytes

    Returns:
        List of text chunks
    """
    if not filepath.exists():
        return []

    text = filepath.read_text(encoding='utf-8', errors='ignore')

    # Split into paragraphs
    paragraphs = text.split('\n\n')

    chunks = []
    current_chunk = []
    current_size = 0

    for para in paragraphs:
        para_size = len(para.encode('utf-8'))

        if current_size + para_size > chunk_size and current_chunk:
            # Save current chunk
            chunks.append('\n\n'.join(current_chunk))
            current_chunk = [para]
            current_size = para_size
        else:
            current_chunk.append(para)
            current_size += para_size

    # Add final chunk
    if current_chunk:
        chunks.append('\n\n'.join(current_chunk))

    return chunks

def generate_phase4_language_iteration(iteration_idx: int, book_chunks: dict, vocab_list: list) -> str:
    """
    Generate Phase 4 language iteration (literature + vocabulary).

    Args:
        iteration_idx: 0-2,499
        book_chunks: Dictionary of book -> chunks
        vocab_list: Vocabulary entries

    Returns:
        Iteration content (~16KB)
    """
    # Rotate through books
    book_names = list(book_chunks.keys())
    if not book_names:
        return "=== NO LITERATURE AVAILABLE ===\n"

    book_name = book_names[iteration_idx % len(book_names)]
    chunks = book_chunks[book_name]

    if not chunks:
        return f"=== {book_name} ===\nNo content available.\n"

    # Get chunk for this iteration
    chunk_idx = (iteration_idx // len(book_names)) % len(chunks)
    literature_chunk = chunks[chunk_idx]

    # Add vocabulary (20 words to fill remaining space)
    vocab_section = []
    if vocab_list:
        start_idx = (iteration_idx * 20) % len(vocab_list)
        for i in range(20):
            idx = (start_idx + i) % len(vocab_list)
            vocab_section.append(format_vocabulary_entry(vocab_list[idx]))

    # Combine
    content_parts = [
        f"=== LITERATURE: {book_name.replace('.txt', '').replace('_', ' ')} ===",
        "",
        literature_chunk,
        "",
        "=== VOCABULARY ===",
        "",
        "\n".join(vocab_section),
    ]

    return "\n".join(content_parts)

def generate_phase5_language_iteration(iteration_idx: int, book_chunks: dict) -> str:
    """
    Generate Phase 5 language iteration (dense academic texts).

    Args:
        iteration_idx: 0-3,332
        book_chunks: Dictionary of book -> chunks

    Returns:
        Iteration content (~16KB)
    """
    # For Phase 5, use larger chunks (8-12KB)
    book_names = list(book_chunks.keys())
    if not book_names:
        return "=== NO LITERATURE AVAILABLE ===\n"

    book_name = book_names[iteration_idx % len(book_names)]
    chunks = book_chunks[book_name]

    if not chunks:
        return f"=== {book_name} ===\nNo content available.\n"

    # Get chunk
    chunk_idx = (iteration_idx // len(book_names)) % len(chunks)
    literature_chunk = chunks[chunk_idx]

    content = f"=== {book_name.replace('.txt', '').replace('_', ' ')} ===\n\n{literature_chunk}"

    return content

def main():
    print("=" * 70)
    print("Phase 4 & 5 Language Generation (Philosophy + Science)")
    print("=" * 70)
    print()

    # Load vocabulary
    print("Loading vocabulary...")
    vocab = load_vocabulary()
    if vocab:
        print(f"  ✓ Loaded {len(vocab):,} vocabulary entries")
    else:
        print("  ⚠ No vocabulary cache (will generate without vocabulary)")
    print()

    # Chunk Phase 4 sources (literature + philosophy)
    print("Chunking Phase 4 sources (4-6KB chunks)...")
    phase4_chunks = {}

    for book_name in PHASE4_SOURCES['literature']:
        book_path = LITERATURE_DIR / book_name
        if book_path.exists():
            chunks = chunk_book(book_path, chunk_size=6000)
            phase4_chunks[book_name] = chunks
            print(f"  ✓ [Lit] {book_name}: {len(chunks)} chunks")
        else:
            print(f"  ⚠ [Lit] {book_name}: Not found")

    for book_name in PHASE4_SOURCES['philosophy']:
        book_path = PHILOSOPHY_DIR / book_name
        if book_path.exists():
            chunks = chunk_book(book_path, chunk_size=6000)
            phase4_chunks[book_name] = chunks
            print(f"  ✓ [Phil] {book_name}: {len(chunks)} chunks")
        else:
            print(f"  ⚠ [Phil] {book_name}: Not found")

    print()

    # Chunk Phase 5 sources (philosophy + science)
    print("Chunking Phase 5 sources (8-12KB chunks)...")
    phase5_chunks = {}

    for book_name in PHASE5_SOURCES['philosophy']:
        book_path = PHILOSOPHY_DIR / book_name
        if book_path.exists():
            chunks = chunk_book(book_path, chunk_size=12000)
            phase5_chunks[book_name] = chunks
            print(f"  ✓ [Phil] {book_name}: {len(chunks)} chunks")
        else:
            print(f"  ⚠ [Phil] {book_name}: Not found")

    for book_name in PHASE5_SOURCES['science']:
        book_path = SCIENCE_DIR / book_name
        if book_path.exists():
            chunks = chunk_book(book_path, chunk_size=12000)
            phase5_chunks[book_name] = chunks
            print(f"  ✓ [Sci] {book_name}: {len(chunks)} chunks")
        else:
            print(f"  ⚠ [Sci] {book_name}: Not found")

    print()

    # Generate Phase 4
    print("Generating Phase 4 iterations (2,500)...")
    PHASE4_OUTPUT.mkdir(parents=True, exist_ok=True)

    for iteration in range(2500):
        content = generate_phase4_language_iteration(iteration, phase4_chunks, vocab)
        filepath = PHASE4_OUTPUT / f"iteration_{iteration:05d}.txt"
        filepath.write_text(content, encoding='utf-8')

        if (iteration + 1) % 500 == 0:
            print(f"  Generated {iteration + 1:,} / 2,500 iterations...")

    print("  ✓ Phase 4 complete")
    print()

    # Generate Phase 5
    print("Generating Phase 5 iterations (3,333)...")
    PHASE5_OUTPUT.mkdir(parents=True, exist_ok=True)

    for iteration in range(3333):
        content = generate_phase5_language_iteration(iteration, phase5_chunks)
        filepath = PHASE5_OUTPUT / f"iteration_{iteration:05d}.txt"
        filepath.write_text(content, encoding='utf-8')

        if (iteration + 1) % 500 == 0:
            print(f"  Generated {iteration + 1:,} / 3,333 iterations...")

    print("  ✓ Phase 5 complete")
    print()

    print("=" * 70)
    print("✓ Phase 4 & 5 Language Generation Complete")
    print("=" * 70)
    print(f"  Phase 4 output: {PHASE4_OUTPUT}/")
    print(f"  Phase 5 output: {PHASE5_OUTPUT}/")

if __name__ == "__main__":
    main()
