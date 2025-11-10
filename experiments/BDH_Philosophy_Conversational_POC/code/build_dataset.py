#!/usr/bin/env python3
"""
Build conversational philosophy + CS dataset for BDH POC.

Dataset composition:
- 25% classical texts (Plato, Aristotle, Euclid, Descartes)
- 75% Stack Exchange (Computer Science discussions)
- Total: 15M characters

Interleaving: Classical text chunk → CS Discussion → Classical text → CS Discussion
"""

import json
import random
import re
from pathlib import Path
from typing import List, Dict
import requests
from datasets import load_dataset

# Paths
DATA_DIR = Path(__file__).parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)

CLASSICAL_DIR = DATA_DIR / "classical_texts"
SE_DIR = DATA_DIR / "stack_exchange"

for d in [CLASSICAL_DIR, SE_DIR]:
    d.mkdir(exist_ok=True)

OUTPUT_FILE = DATA_DIR / "interleaved_15M.txt"

# Target sizes
TARGET_CLASSICAL = 3_750_000  # 25%
TARGET_SE = 11_250_000        # 75%
TARGET_TOTAL = 15_000_000

print("=" * 70)
print("BDH Philosophy + CS Conversational Dataset Builder")
print("=" * 70)
print(f"\nTarget: {TARGET_TOTAL:,} characters")
print(f"  Classical texts: {TARGET_CLASSICAL:,} (25%)")
print(f"  CS Stack Exchange:  {TARGET_SE:,} (75%)")
print()

# ============================================================================
# Part 1: Download Classical Texts
# ============================================================================

print("Part 1: Downloading Classical Texts")
print("-" * 70)

CLASSICAL_SOURCES = {
    "plato_euthyphro": "https://www.gutenberg.org/cache/epub/1642/pg1642.txt",
    "plato_apology": "https://www.gutenberg.org/cache/epub/1656/pg1656.txt",
    "plato_republic_1": "https://www.gutenberg.org/files/1497/1497-0.txt",  # Full, will extract Book I
    "aristotle_ethics": "https://www.gutenberg.org/files/8438/8438-0.txt",
    "descartes_meditations": "https://www.gutenberg.org/files/59/59-0.txt",
}

def download_gutenberg(url: str, name: str) -> str:
    """Download and clean Gutenberg text."""
    filepath = CLASSICAL_DIR / f"{name}.txt"

    if filepath.exists():
        print(f"  ✓ {name} (cached)")
        return filepath.read_text(encoding='utf-8')

    print(f"  Downloading {name}...")
    response = requests.get(url)
    response.raise_for_status()
    text = response.text

    # Remove Gutenberg header/footer
    start_markers = [
        "*** START OF THIS PROJECT GUTENBERG",
        "*** START OF THE PROJECT GUTENBERG",
        "***START OF THE PROJECT GUTENBERG"
    ]
    end_markers = [
        "*** END OF THIS PROJECT GUTENBERG",
        "*** END OF THE PROJECT GUTENBERG",
        "***END OF THE PROJECT GUTENBERG",
        "End of the Project Gutenberg"
    ]

    for marker in start_markers:
        if marker in text:
            text = text.split(marker, 1)[1]
            break

    for marker in end_markers:
        if marker in text:
            text = text.split(marker, 1)[0]
            break

    # Basic cleaning
    text = re.sub(r'\r\n', '\n', text)  # Normalize newlines
    text = re.sub(r'\n{3,}', '\n\n', text)  # Max 2 consecutive newlines
    text = text.strip()

    filepath.write_text(text, encoding='utf-8')
    print(f"  ✓ {name} ({len(text):,} chars)")
    return text

classical_texts = {}
for name, url in CLASSICAL_SOURCES.items():
    classical_texts[name] = download_gutenberg(url, name)

print(f"\n✓ Downloaded {len(classical_texts)} classical texts")
print(f"  Total: {sum(len(t) for t in classical_texts.values()):,} characters")

# ============================================================================
# Part 2: Download Stack Exchange
# ============================================================================

print("\nPart 2: Downloading Stack Exchange")
print("-" * 70)

def format_se_thread(thread: Dict) -> str:
    """Format Stack Exchange thread as readable text."""
    parts = []

    # Question (CS SE has 'title' and 'body')
    title = thread.get('title', '')
    body = thread.get('body', '')
    parts.append(f"Q: {title}\n{body}\n")

    return "\n".join(parts)

print("  Loading Computer Science Stack Exchange...")
try:
    from datasets import load_dataset

    # Load CS Stack Exchange dataset
    cs_se = load_dataset("habedi/stack-exchange-dataset", split="train")

    se_texts = []
    se_chars = 0

    for thread in cs_se:
        if se_chars >= TARGET_SE:
            break

        # Quality filter: reasonable title and body length
        title_len = len(thread.get('title', ''))
        body_len = len(thread.get('body', ''))

        if (title_len >= 20 and body_len >= 100):
            text = format_se_thread(thread)
            se_texts.append(text)
            se_chars += len(text)

    print(f"  ✓ Computer Science SE: {len(se_texts)} threads, {se_chars:,} chars")

except Exception as e:
    print(f"  ⚠ Could not load CS Stack Exchange: {e}")
    print(f"  Creating sample data instead...")
    se_texts = ["Sample computer science discussion text. " * 1000]
    se_chars = sum(len(t) for t in se_texts)

# Save SE data
se_file = SE_DIR / "cs_se.txt"
se_file.write_text("\n\n---\n\n".join(se_texts), encoding='utf-8')
print(f"  Saved to {se_file}")

# ============================================================================
# Part 3: Chunk and Interleave
# ============================================================================

print("\nPart 3: Chunking and Interleaving")
print("-" * 70)

def chunk_text(text: str, chunk_size: int = 600, max_chunks: int = None) -> List[str]:
    """Split text into chunks, preserving paragraph boundaries."""
    paragraphs = text.split('\n\n')
    chunks = []
    current_chunk = ""

    for para in paragraphs:
        if len(current_chunk) + len(para) > chunk_size and current_chunk:
            chunks.append(current_chunk.strip())
            current_chunk = para
        else:
            current_chunk += "\n\n" + para if current_chunk else para

        if max_chunks and len(chunks) >= max_chunks:
            break

    if current_chunk and (not max_chunks or len(chunks) < max_chunks):
        chunks.append(current_chunk.strip())

    return chunks[:max_chunks] if max_chunks else chunks

# Chunk classical texts
print("  Chunking classical texts...")
classical_chunks = []
for name, text in classical_texts.items():
    chunks = chunk_text(text, chunk_size=700)
    classical_chunks.extend(chunks)
    print(f"    {name}: {len(chunks)} chunks")

# Limit to target size
classical_chars = sum(len(c) for c in classical_chunks)
if classical_chars > TARGET_CLASSICAL:
    # Trim to target
    total = 0
    trimmed = []
    for chunk in classical_chunks:
        if total + len(chunk) > TARGET_CLASSICAL:
            break
        trimmed.append(chunk)
        total += len(chunk)
    classical_chunks = trimmed

print(f"  ✓ Classical: {len(classical_chunks)} chunks, {sum(len(c) for c in classical_chunks):,} chars")

# Chunk discussions
print("  Chunking discussions...")
discussion_chunks = []
for text in se_texts:
    chunks = chunk_text(text, chunk_size=400)
    discussion_chunks.extend(chunks)

# Limit to target
discussion_chars = sum(len(c) for c in discussion_chunks)
if discussion_chars > TARGET_SE:
    total = 0
    trimmed = []
    for chunk in discussion_chunks:
        if total + len(chunk) > TARGET_SE:
            break
        trimmed.append(chunk)
        total += len(chunk)
    discussion_chunks = trimmed

print(f"  ✓ CS Discussions: {len(discussion_chunks)} chunks, {sum(len(c) for c in discussion_chunks):,} chars")

# Interleave
print("\n  Interleaving...")
interleaved = []
classic_idx = 0
discuss_idx = 0

while classic_idx < len(classical_chunks) and discuss_idx < len(discussion_chunks):
    # Classical chunk
    interleaved.append(classical_chunks[classic_idx])
    classic_idx += 1

    # Discussion chunk
    if discuss_idx < len(discussion_chunks):
        interleaved.append(discussion_chunks[discuss_idx])
        discuss_idx += 1

    # Add 2 more CS discussions (75% CS, 25% classical pattern)
    for _ in range(2):
        if discuss_idx < len(discussion_chunks):
            interleaved.append(discussion_chunks[discuss_idx])
            discuss_idx += 1

# Add remaining
interleaved.extend(classical_chunks[classic_idx:])
interleaved.extend(discussion_chunks[discuss_idx:])

# Shuffle at macro level (groups of 10 chunks)
print("  Shuffling...")
groups = [interleaved[i:i+10] for i in range(0, len(interleaved), 10)]
random.shuffle(groups)
interleaved = [chunk for group in groups for chunk in group]

# ============================================================================
# Part 4: Save Final Dataset
# ============================================================================

print("\nPart 4: Saving Dataset")
print("-" * 70)

final_text = "\n\n".join(interleaved)
final_chars = len(final_text)

# Trim or pad to target
if final_chars > TARGET_TOTAL:
    final_text = final_text[:TARGET_TOTAL]
    final_chars = TARGET_TOTAL

print(f"  Final size: {final_chars:,} characters")
print(f"  Chunks: {len(interleaved)}")
print(f"  Saving to {OUTPUT_FILE}...")

OUTPUT_FILE.write_text(final_text, encoding='utf-8')

print(f"\n✓ Dataset created successfully!")
print(f"  File: {OUTPUT_FILE}")
print(f"  Size: {final_chars:,} characters")
print(f"  Target iterations: {final_chars // 256:,} (block_size=256)")
print()

# Create metadata
metadata = {
    "total_characters": final_chars,
    "total_chunks": len(interleaved),
    "classical_texts": len(classical_chunks),
    "discussion_chunks": len(discussion_chunks),
    "sources": {
        "classical": list(classical_texts.keys()),
        "stack_exchange": "computer_science"
    },
    "composition": {
        "classical_pct": len(classical_chunks) / len(interleaved) * 100,
        "discussion_pct": len(discussion_chunks) / len(interleaved) * 100
    }
}

metadata_file = DATA_DIR / "dataset_metadata.json"
metadata_file.write_text(json.dumps(metadata, indent=2), encoding='utf-8')
print(f"  Metadata: {metadata_file}")
print()
print("=" * 70)
print("Dataset ready for training!")
print("=" * 70)
