#!/usr/bin/env python3
"""
Build Comprehensive Hierarchical Curriculum Database

Creates a 10-level curriculum using all 210MB of available training data.
Structures progression from basic primitives to abstract reasoning.

Created: 2025-11-04
"""

import json
import psycopg2
from pathlib import Path
from typing import List, Dict
import random

# Database connection
DB_NAME = 'bdh_comprehensive_curriculum'
DB_USER = 'todd'

# Curriculum structure (10 levels) - COMPREHENSIVE EDITION
CURRICULUM_LEVELS = {
    0: {
        'name': 'Foundations',
        'description': 'Byte patterns, syllables, basic arithmetic primitives',
        'files': [
            'syllables.jsonl',
            'math_primitives.jsonl',
            'math-primitives/arithmetic/simple.txt',
            'arithmetic/level0.jsonl'
        ],
        'target_samples': 3000
    },
    1: {
        'name': 'Early Literacy',
        'description': 'Simple text, basic vocabulary, early chapters',
        'files': [
            'progressive_texts/alice/chapter_01.txt',
            'progressive_texts/alice/chapter_02.txt',
            'progressive_texts/alice/chapter_03.txt',
            'progressive_texts/alice_wonderland.txt',  # Full Alice
            'progressive_texts/shakespeare/sonnets_001_005.txt',
            'progressive_texts/shakespeare/sonnets_006_010.txt',
            'progressive_texts/shakespeare/sonnets_011_015.txt',
            'progressive_texts/shakespeare_sonnets.txt',  # Full sonnets
        ],
        'target_samples': 4000
    },
    2: {
        'name': 'Intermediate Language',
        'description': 'Structured data, basic code, OS operations',
        'files': [
            'os_operations.jsonl',
            'python_examples/level2.jsonl',
            'python_examples/level3.jsonl',
            'arithmetic/level1.jsonl',
        ],
        'target_samples': 3000
    },
    3: {
        'name': 'Advanced Language - Early War and Peace',
        'description': 'Rich literature, complex narratives (chapters 1-100)',
        'files': [
            # War and Peace chapters 1-100
            f'progressive_texts/war_peace/chapter_{i:03d}.txt'
            for i in range(1, 101)
        ],
        'target_samples': 8000
    },
    4: {
        'name': 'Technical Domains',
        'description': 'Advanced code, mathematics, structured reasoning',
        'files': [
            'python_examples/level4.jsonl',
            'python_examples/level5.jsonl',
            'python_examples/train.jsonl',  # FULL Python dataset (5.1MB)
            'python_examples/val.jsonl',
            'arithmetic/train.jsonl',
            'vocabulary_50k.jsonl',
        ],
        'target_samples': 15000
    },
    5: {
        'name': 'Cross-Modal Integration',
        'description': 'Audio transcripts, image captions, phonetics',
        'files': [
            'audio/esc50_spectrograms.jsonl',
            'audio/librispeech_transcripts.jsonl',
            'image/coco_captions.jsonl.full',  # FULL COCO (72MB)
        ],
        'target_samples': 20000
    },
    6: {
        'name': 'Abstract Reasoning I',
        'description': 'Mathematical reasoning (algebra, geometry)',
        'files': [
            'gsm8k/train.txt',  # Grade school math
            'gsm8k/test.txt',   # Test set too
            'MATH/train.txt',   # Competition mathematics
        ],
        'target_samples': 10000
    },
    7: {
        'name': 'Abstract Reasoning II',
        'description': 'Advanced mathematics, pattern recognition',
        'files': [
            'arc/train.txt',  # ARC visual reasoning
            'arc/val.txt',    # ARC validation
            'MATH/test.txt',  # More math problems
        ],
        'target_samples': 10000
    },
    8: {
        'name': 'Advanced Literature - Mid War and Peace',
        'description': 'War and Peace (chapters 101-250), complex narratives',
        'files': [
            # War and Peace chapters 101-250
            f'progressive_texts/war_peace/chapter_{i:03d}.txt'
            for i in range(101, 251)
        ] + ['progressive_texts/war_and_peace.txt'],  # Full text for context
        'target_samples': 10000
    },
    9: {
        'name': 'Expert Integration',
        'description': 'Cross-domain synthesis, phonetics, final chapters',
        'files': [
            'audio/phonetic_pronunciations.jsonl',  # 23MB phonetics
        ] + [
            # War and Peace chapters 251-365 (final chapters)
            f'progressive_texts/war_peace/chapter_{i:03d}.txt'
            for i in range(251, 366)
        ],
        'target_samples': 15000
    }
}


def create_database():
    """Create database and schema."""
    # Connect to PostgreSQL
    conn = psycopg2.connect(dbname='postgres', user=DB_USER)
    conn.autocommit = True
    cursor = conn.cursor()

    # Drop existing database if exists
    cursor.execute(f"DROP DATABASE IF EXISTS {DB_NAME}")
    cursor.execute(f"CREATE DATABASE {DB_NAME}")

    cursor.close()
    conn.close()

    print(f"✓ Database '{DB_NAME}' created")


def create_schema():
    """Create tables."""
    conn = psycopg2.connect(dbname=DB_NAME, user=DB_USER)
    cursor = conn.cursor()

    # Main curriculum table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS curriculum (
            id SERIAL PRIMARY KEY,
            level INTEGER NOT NULL,
            source_file TEXT NOT NULL,
            text TEXT NOT NULL,
            byte_length INTEGER NOT NULL,
            metadata JSONB,
            created_at TIMESTAMP DEFAULT NOW()
        )
    """)

    # Create indexes
    cursor.execute("CREATE INDEX idx_level ON curriculum(level)")
    cursor.execute("CREATE INDEX idx_byte_length ON curriculum(byte_length)")

    # Curriculum metadata
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS curriculum_metadata (
            id SERIAL PRIMARY KEY,
            level INTEGER NOT NULL UNIQUE,
            name TEXT NOT NULL,
            description TEXT NOT NULL,
            target_samples INTEGER NOT NULL,
            actual_samples INTEGER DEFAULT 0,
            total_bytes INTEGER DEFAULT 0
        )
    """)

    conn.commit()
    cursor.close()
    conn.close()

    print("✓ Schema created")


def load_jsonl_file(filepath: Path) -> List[str]:
    """Load JSONL file and extract text."""
    texts = []
    with open(filepath, 'r') as f:
        for line in f:
            try:
                data = json.loads(line)
                # Try different keys for text content
                text = data.get('text') or data.get('content') or data.get('prompt') or data.get('question') or str(data)
                if text and len(text) > 10:  # Filter out very short texts
                    texts.append(text)
            except:
                continue
    return texts


def load_txt_file(filepath: Path, chunk_size: int = 2048) -> List[str]:
    """Load text file and chunk into samples."""
    with open(filepath, 'r', errors='ignore') as f:
        content = f.read()

    # Split into chunks
    chunks = []
    for i in range(0, len(content), chunk_size):
        chunk = content[i:i+chunk_size]
        if len(chunk) > 100:  # Skip very small chunks
            chunks.append(chunk)

    return chunks


def load_file(filepath: Path) -> List[str]:
    """Load file based on extension."""
    if filepath.suffix == '.jsonl' or filepath.suffix == '.json':
        return load_jsonl_file(filepath)
    else:
        return load_txt_file(filepath)


def populate_level(conn, level_num: int, level_config: Dict, base_path: Path):
    """Populate database with samples for a given level."""
    cursor = conn.cursor()

    # Insert metadata
    cursor.execute("""
        INSERT INTO curriculum_metadata (level, name, description, target_samples)
        VALUES (%s, %s, %s, %s)
        ON CONFLICT (level) DO UPDATE SET
            name = EXCLUDED.name,
            description = EXCLUDED.description,
            target_samples = EXCLUDED.target_samples
    """, (level_num, level_config['name'], level_config['description'], level_config['target_samples']))

    # Collect all texts from files
    all_texts = []
    for file_path in level_config['files']:
        full_path = base_path / file_path
        if not full_path.exists():
            print(f"  ⚠️  Skipping missing file: {file_path}")
            continue

        print(f"  Loading: {file_path}")
        texts = load_file(full_path)
        for text in texts:
            all_texts.append({
                'text': text,
                'source': file_path
            })

    # Sample if we have more than target
    target = level_config['target_samples']
    if len(all_texts) > target:
        all_texts = random.sample(all_texts, target)

    # Insert texts
    total_bytes = 0
    for item in all_texts:
        text = item['text']
        byte_length = len(text.encode('utf-8'))
        total_bytes += byte_length

        cursor.execute("""
            INSERT INTO curriculum (level, source_file, text, byte_length, metadata)
            VALUES (%s, %s, %s, %s, %s)
        """, (level_num, item['source'], text, byte_length, json.dumps({'source': item['source']})))

    # Update metadata with actual counts
    cursor.execute("""
        UPDATE curriculum_metadata
        SET actual_samples = %s, total_bytes = %s
        WHERE level = %s
    """, (len(all_texts), total_bytes, level_num))

    conn.commit()
    cursor.close()

    return len(all_texts), total_bytes


def generate_iteration_order(conn, output_file: Path, seed: int = 42):
    """Generate fixed iteration order for reproducibility."""
    cursor = conn.cursor()

    # Get total samples
    cursor.execute("SELECT COUNT(*) FROM curriculum")
    total_samples = cursor.fetchone()[0]

    # Get all IDs
    cursor.execute("SELECT id FROM curriculum ORDER BY id")
    all_samples = [row[0] for row in cursor.fetchall()]

    # Shuffle with fixed seed
    random.seed(seed)
    random.shuffle(all_samples)

    # Create iteration order in Phase3Dataset expected format
    iteration_order = {
        'iteration_ids': all_samples,
        'seed': seed
    }

    # Write to file
    with open(output_file, 'w') as f:
        json.dump(iteration_order, f, indent=2)

    cursor.close()

    print(f"✓ Generated iteration order: {len(all_samples)} samples")
    return len(all_samples)


def main():
    """Build comprehensive curriculum database."""
    print("\n" + "=" * 70)
    print("Building Comprehensive Hierarchical Curriculum Database")
    print("=" * 70 + "\n")

    base_path = Path(__file__).parent

    # Create database and schema
    create_database()
    create_schema()

    # Connect for data loading
    conn = psycopg2.connect(dbname=DB_NAME, user=DB_USER)

    # Populate each level
    total_samples = 0
    total_bytes = 0

    for level_num in sorted(CURRICULUM_LEVELS.keys()):
        level_config = CURRICULUM_LEVELS[level_num]
        print(f"\nLevel {level_num}: {level_config['name']}")
        print(f"  Description: {level_config['description']}")
        print(f"  Target: {level_config['target_samples']} samples")

        samples, byte_count = populate_level(conn, level_num, level_config, base_path)

        print(f"  ✓ Loaded: {samples:,} samples ({byte_count / 1024 / 1024:.2f} MB)")
        total_samples += samples
        total_bytes += byte_count

    # Generate iteration order
    iteration_order_file = base_path / "comprehensive_iteration_order.json"
    num_iterations = generate_iteration_order(conn, iteration_order_file)

    conn.close()

    # Print summary
    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)
    print(f"Total samples: {total_samples:,}")
    print(f"Total size: {total_bytes / 1024 / 1024:.2f} MB")
    print(f"Iterations: {num_iterations:,}")
    print(f"Database: {DB_NAME}")
    print(f"Iteration order: {iteration_order_file}")
    print("=" * 70 + "\n")

    print("✓ Comprehensive curriculum database ready!")
    print(f"\nTo use in training:")
    print(f"  Database: {DB_NAME}")
    print(f"  Iteration order: {iteration_order_file}")


if __name__ == "__main__":
    main()
