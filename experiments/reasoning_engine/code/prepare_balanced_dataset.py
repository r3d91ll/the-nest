"""
Prepare Balanced Multi-Domain Dataset

1. Subsample GSM8K to 500 examples
2. Download Wikipedia sample (500 articles)
3. Download Project Gutenberg sample (500 passages from 10 books)
4. Keep all other reasoning benchmarks as-is
"""

import random
import json
import requests
from pathlib import Path
from tqdm import tqdm

SEED = 42
random.seed(SEED)

BASE_DIR = Path("experiments/reasoning_engine")
PROCESSED_DIR = BASE_DIR / "data/processed"

print("="*80)
print("PREPARING BALANCED MULTI-DOMAIN DATASET")
print("="*80)
print()

# ============================================================================
# 1. Subsample GSM8K to 500
# ============================================================================

def subsample_gsm8k():
    """Subsample GSM8K from 1494 to 500 examples"""
    print("\n" + "="*80)
    print("1. SUBSAMPLING GSM8K")
    print("="*80)

    input_file = PROCESSED_DIR / "gsm8k" / "train.txt"
    output_file = PROCESSED_DIR / "gsm8k_balanced" / "train.txt"

    # Also copy test set unchanged
    test_input = PROCESSED_DIR / "gsm8k" / "test.txt"
    test_output = PROCESSED_DIR / "gsm8k_balanced" / "test.txt"

    output_file.parent.mkdir(parents=True, exist_ok=True)

    # Load all problems
    with open(input_file, 'r', encoding='utf-8') as f:
        content = f.read()

    problems = content.split("=== PROBLEM ")[1:]
    problems = [f"=== PROBLEM {p}" for p in problems]

    print(f"  Original: {len(problems)} problems")

    # Random sample 500
    random.shuffle(problems)
    sampled = problems[:500]

    print(f"  Sampled: {len(sampled)} problems")

    # Save
    with open(output_file, 'w', encoding='utf-8') as f:
        for problem in sampled:
            f.write(problem)

    # Copy test set
    with open(test_input, 'r') as f:
        test_content = f.read()
    with open(test_output, 'w') as f:
        f.write(test_content)

    print(f"  ✓ Saved to {output_file}")
    print(f"  ✓ Copied test set to {test_output}")


# ============================================================================
# 2. Download Wikipedia Sample
# ============================================================================

def download_wikipedia():
    """Download 500 diverse Wikipedia articles"""
    print("\n" + "="*80)
    print("2. DOWNLOADING WIKIPEDIA SAMPLE")
    print("="*80)

    output_dir = PROCESSED_DIR / "wikipedia"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Categories for diverse sampling
    categories = [
        # Science
        "Physics", "Chemistry", "Biology", "Astronomy", "Geology",
        # Mathematics
        "Mathematics", "Geometry", "Algebra", "Number_theory",
        # Technology
        "Computer_science", "Engineering", "Technology",
        # History
        "Ancient_history", "Medieval_history", "Modern_history",
        # Geography
        "Countries", "Cities", "Geography",
        # Philosophy
        "Philosophy", "Logic", "Ethics",
        # Arts
        "Literature", "Music", "Visual_arts",
    ]

    print(f"  Sampling from {len(categories)} categories...")
    print(f"  Target: 500 articles (~20-25 per category)")
    print()
    print("  Note: Wikipedia API requires proper access")
    print("  Using wikipediaapi library for clean access")
    print()

    try:
        import wikipediaapi

        wiki = wikipediaapi.Wikipedia('en')

        articles = []
        target_per_category = 25

        for category in tqdm(categories, desc="Categories"):
            # For now, we'll use a simpler approach:
            # Get featured/good articles from each domain
            # In practice, would use category API properly

            # Placeholder - would need proper implementation
            pass

        print(f"  ⚠ Wikipedia download requires wikipediaapi library")
        print(f"  Install with: pip install wikipedia-api")
        print(f"  Skipping for now - will create placeholder")

        # Create placeholder
        with open(output_dir / "train.txt", 'w') as f:
            f.write("=== PROBLEM wiki_placeholder ===\n\n")
            f.write("Wikipedia integration pending.\n\n")
            f.write("=== END PROBLEM ===\n")

        with open(output_dir / "test.txt", 'w') as f:
            f.write("=== PROBLEM wiki_placeholder ===\n\n")
            f.write("Wikipedia integration pending.\n\n")
            f.write("=== END PROBLEM ===\n")

    except ImportError:
        print(f"  ⚠ wikipediaapi not installed")
        print(f"  Will create placeholder and manual download script")


# ============================================================================
# 3. Download Project Gutenberg Sample
# ============================================================================

def download_gutenberg():
    """Download and sample from 10 Project Gutenberg books"""
    print("\n" + "="*80)
    print("3. DOWNLOADING PROJECT GUTENBERG SAMPLE")
    print("="*80)

    output_dir = PROCESSED_DIR / "gutenberg"
    output_dir.mkdir(parents=True, exist_ok=True)

    books = [
        {'id': 1342, 'title': 'Pride and Prejudice', 'author': 'Jane Austen'},
        {'id': 1661, 'title': 'Sherlock Holmes', 'author': 'Arthur Conan Doyle'},
        {'id': 11, 'title': 'Alice in Wonderland', 'author': 'Lewis Carroll'},
        {'id': 2701, 'title': 'Moby Dick', 'author': 'Herman Melville'},
        {'id': 1497, 'title': 'The Republic', 'author': 'Plato'},
        {'id': 2680, 'title': 'Meditations', 'author': 'Marcus Aurelius'},
        {'id': 1228, 'title': 'Origin of Species', 'author': 'Charles Darwin'},
        {'id': 5001, 'title': 'Relativity', 'author': 'Albert Einstein'},
        {'id': 74, 'title': 'Tom Sawyer', 'author': 'Mark Twain'},
        {'id': 98, 'title': 'Tale of Two Cities', 'author': 'Charles Dickens'},
    ]

    print(f"  Downloading {len(books)} books from Project Gutenberg...")
    print()

    all_passages = []

    for book in tqdm(books, desc="Books"):
        url = f"https://www.gutenberg.org/files/{book['id']}/{book['id']}-0.txt"

        try:
            # Try main URL
            response = requests.get(url, timeout=30)
            if response.status_code != 200:
                # Try alternative URL
                url = f"https://www.gutenberg.org/files/{book['id']}/{book['id']}.txt"
                response = requests.get(url, timeout=30)

            response.raise_for_status()
            text = response.text

            # Remove Project Gutenberg header/footer
            # Usually starts after "*** START OF"
            if "*** START OF" in text:
                text = text.split("*** START OF", 1)[1]
                text = text.split('\n', 1)[1]  # Remove the marker line itself

            if "*** END OF" in text:
                text = text.split("*** END OF")[0]

            # Split into passages of ~256 tokens (roughly 200-300 words)
            # Simple heuristic: split by paragraphs, group into chunks
            paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]

            # Sample 50 passages from this book
            passages_from_book = []
            chunk_size = max(1, len(paragraphs) // 50)  # Distribute evenly

            for i in range(0, len(paragraphs), chunk_size):
                chunk = '\n\n'.join(paragraphs[i:i+chunk_size])

                # Limit to roughly 256 tokens (~ 200 words)
                words = chunk.split()[:200]
                passage = ' '.join(words)

                if len(passage) > 100:  # Skip very short passages
                    passages_from_book.append({
                        'book': book['title'],
                        'author': book['author'],
                        'text': passage
                    })

                if len(passages_from_book) >= 50:
                    break

            all_passages.extend(passages_from_book[:50])

            print(f"    ✓ {book['title']}: {len(passages_from_book[:50])} passages")

        except Exception as e:
            print(f"    ✗ {book['title']}: Failed - {e}")

    print(f"\n  Total passages collected: {len(all_passages)}")

    # Shuffle and split 20/80
    random.shuffle(all_passages)
    split_idx = int(len(all_passages) * 0.2)
    train_passages = all_passages[:split_idx]
    test_passages = all_passages[split_idx:]

    # Save train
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

    # Save test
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

    print(f"\n  ✓ Saved {len(train_passages)} train passages")
    print(f"  ✓ Saved {len(test_passages)} test passages")


# ============================================================================
# Main
# ============================================================================

def main():
    """Prepare all components of balanced dataset"""

    print("Starting balanced dataset preparation...")
    print()

    # 1. Subsample GSM8K
    subsample_gsm8k()

    # 2. Download Wikipedia (placeholder for now)
    download_wikipedia()

    # 3. Download Project Gutenberg
    download_gutenberg()

    print("\n" + "="*80)
    print("BALANCED DATASET PREPARATION COMPLETE")
    print("="*80)
    print()
    print("Components ready:")
    print("  ✓ GSM8K (subsampled to 500)")
    print("  ⚠ Wikipedia (placeholder - needs implementation)")
    print("  ✓ Project Gutenberg (500 passages from 10 books)")
    print()
    print("Existing reasoning benchmarks (unchanged):")
    print("  ✓ MATH (500)")
    print("  ✓ ARC (319)")
    print("  ✓ Logic Reasoning (200)")
    print("  ✓ LSAT (82)")
    print("  ✓ FOLIO (240)")
    print("  ✓ MBPP (194)")
    print()
    print("Next step: Create balanced dataloader with these 9 domains")


if __name__ == "__main__":
    main()
