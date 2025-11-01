"""
Get full Project Gutenberg dataset: 2500 passages total
- 250 passages per book × 10 books
- 20/80 split = 500 train, 2000 test
"""

import random
import requests
from pathlib import Path
from tqdm import tqdm
import re

SEED = 42
random.seed(SEED)

PROCESSED_DIR = Path("experiments/reasoning_engine/data/processed")

books = [
    {'id': 1342, 'title': 'Pride and Prejudice', 'author': 'Jane Austen'},
    {'id': 1661, 'title': 'Sherlock Holmes', 'author': 'Arthur Conan Doyle'},
    {'id': 11, 'title': 'Alice in Wonderland', 'author': 'Lewis Carroll'},
    {'id': 2701, 'title': 'Moby Dick', 'author': 'Herman Melville'},
    {'id': 1497, 'title': 'The Republic', 'author': 'Plato'},
    {'id': 2680, 'title': 'Meditations', 'author': 'Marcus Aurelius'},
    {'id': 1228, 'title': 'Origin of Species', 'author': 'Charles Darwin'},
    {'id': 84, 'title': 'Frankenstein', 'author': 'Mary Shelley'},
    {'id': 74, 'title': 'Tom Sawyer', 'author': 'Mark Twain'},
    {'id': 98, 'title': 'Tale of Two Cities', 'author': 'Charles Dickens'},
]

print("="*80)
print("DOWNLOADING FULL PROJECT GUTENBERG DATASET")
print("="*80)
print(f"Target: 250 passages per book × 10 books = 2500 total")
print(f"Split: 500 train (20%) / 2000 test (80%)")
print()

all_passages = []

for book in tqdm(books, desc="Downloading books"):
    # Try multiple URL formats
    urls_to_try = [
        f"https://www.gutenberg.org/files/{book['id']}/{book['id']}-0.txt",
        f"https://www.gutenberg.org/files/{book['id']}/{book['id']}.txt",
        f"https://www.gutenberg.org/cache/epub/{book['id']}/pg{book['id']}.txt",
    ]

    text = None
    for url in urls_to_try:
        try:
            response = requests.get(url, timeout=30)
            if response.status_code == 200:
                text = response.text
                break
        except:
            continue

    if not text:
        print(f"  ✗ {book['title']}: All URLs failed")
        continue

    # Clean Project Gutenberg header/footer
    if "*** START OF" in text:
        text = text.split("*** START OF", 1)[1]
        if '\n' in text:
            text = text.split('\n', 1)[1]

    if "*** END OF" in text:
        text = text.split("*** END OF")[0]

    # Split into sentences
    sentences = re.split(r'[.!?]+\s+', text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 20]

    # Group sentences into passages of ~200 words
    passages_from_book = []
    current_passage = []
    current_word_count = 0

    for sentence in sentences:
        words = sentence.split()
        current_passage.append(sentence)
        current_word_count += len(words)

        # Once we hit ~200 words, save passage
        if current_word_count >= 180:
            passage_text = '. '.join(current_passage) + '.'
            if len(passage_text) > 200:  # Minimum length
                passages_from_book.append({
                    'book': book['title'],
                    'author': book['author'],
                    'text': passage_text
                })

            current_passage = []
            current_word_count = 0

            # Get 250 passages from this book
            if len(passages_from_book) >= 250:
                break

    all_passages.extend(passages_from_book)
    print(f"  ✓ {book['title']}: {len(passages_from_book)} passages")

print(f"\nTotal passages: {len(all_passages)}")

# Shuffle and split 20/80
random.shuffle(all_passages)
split_idx = int(len(all_passages) * 0.2)
train_passages = all_passages[:split_idx]
test_passages = all_passages[split_idx:]

print(f"Train: {len(train_passages)}")
print(f"Test: {len(test_passages)}")

# Save
output_dir = PROCESSED_DIR / "gutenberg"
output_dir.mkdir(parents=True, exist_ok=True)

with open(output_dir / "train.txt", 'w', encoding='utf-8') as f:
    for i, passage in enumerate(train_passages):
        problem = (
            f"=== PROBLEM gutenberg_{i} ===\n\n"
            f"Book: {passage['book']}\n"
            f"Author: {passage['author']}\n\n"
            f"{passage['text']}\n\n"
            f"=== END PROBLEM ===\n"
        )
        f.write(problem)

with open(output_dir / "test.txt", 'w', encoding='utf-8') as f:
    for i, passage in enumerate(test_passages):
        problem = (
            f"=== PROBLEM gutenberg_{i} ===\n\n"
            f"Book: {passage['book']}\n"
            f"Author: {passage['author']}\n\n"
            f"{passage['text']}\n\n"
            f"=== END PROBLEM ===\n"
        )
        f.write(problem)

print(f"\n✓ Saved {len(train_passages)} train passages to {output_dir / 'train.txt'}")
print(f"✓ Saved {len(test_passages)} test passages to {output_dir / 'test.txt'}")
print()
print("✓ Project Gutenberg dataset ready!")
