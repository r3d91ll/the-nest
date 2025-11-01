"""
Calculate token counts for the proposed balanced dataset
and propose Project Gutenberg book selection
"""

print("="*80)
print("TOKEN COUNT ANALYSIS - BALANCED MULTI-DOMAIN DATASET")
print("="*80)
print()

# Proposed dataset
domains = {
    'MATH': {'train': 500, 'test': 2000},
    'GSM8K': {'train': 500, 'test': 2000},  # Subsampled
    'ARC': {'train': 319, 'test': 1276},
    'Logic Reasoning': {'train': 200, 'test': 800},
    'LSAT': {'train': 82, 'test': 331},
    'FOLIO': {'train': 240, 'test': 964},
    'MBPP': {'train': 194, 'test': 780},
    'Wikipedia': {'train': 500, 'test': 2000},
    'Project Gutenberg': {'train': 500, 'test': 2000},
}

# Calculate example counts
total_train_examples = sum(d['train'] for d in domains.values())
total_test_examples = sum(d['test'] for d in domains.values())
total_examples = total_train_examples + total_test_examples

print(f"EXAMPLE COUNTS:")
print(f"  Train examples: {total_train_examples:,}")
print(f"  Test examples:  {total_test_examples:,}")
print(f"  Total examples: {total_examples:,}")
print()

# Calculate token counts
BLOCK_SIZE = 256  # Tokens per example (our sequence length)

total_train_tokens = total_train_examples * BLOCK_SIZE
total_test_tokens = total_test_examples * BLOCK_SIZE
total_tokens = total_train_tokens + total_test_tokens

print(f"TOKEN COUNTS (at {BLOCK_SIZE} tokens per example):")
print(f"  Train tokens: {total_train_tokens:,} ({total_train_tokens/1e6:.2f}M)")
print(f"  Test tokens:  {total_test_tokens:,} ({total_test_tokens/1e6:.2f}M)")
print(f"  Total tokens: {total_tokens:,} ({total_tokens/1e6:.2f}M)")
print()

# Training iterations
BATCH_SIZE = 32
MAX_ITERS = 5000

tokens_per_batch = BATCH_SIZE * BLOCK_SIZE
total_training_tokens = MAX_ITERS * tokens_per_batch

print(f"TRAINING TOKEN THROUGHPUT:")
print(f"  Batch size: {BATCH_SIZE}")
print(f"  Iterations: {MAX_ITERS:,}")
print(f"  Tokens per batch: {tokens_per_batch:,}")
print(f"  Total tokens seen during training: {total_training_tokens:,} ({total_training_tokens/1e6:.1f}M)")
print()

# How many times each token is seen
coverage_train = total_training_tokens / total_train_tokens
print(f"TRAINING COVERAGE:")
print(f"  Each training token seen ~{coverage_train:.1f}x on average")
print()

# Compare to other datasets
print("="*80)
print("COMPARISON TO OTHER TRAINING SETS")
print("="*80)
print()

comparisons = [
    ("GPT-2 Small", 117_000_000, "117M params, WebText (~40GB)"),
    ("GPT-2 Medium", 345_000_000, "345M params, WebText"),
    ("TinyStories", 2_100_000_000, "2.1B tokens, synthetic children's stories"),
    ("Our Shakespeare", 1_000_000, "1M tokens, single domain"),
    ("Our ARC", 500_000, "~500K tokens, single domain"),
    ("Our MATH", 800_000, "~800K tokens, single domain"),
    ("Proposed Multi-Domain", total_tokens, "9 domains, reasoning-focused"),
]

print(f"{'Dataset':<30} {'Tokens':<20} {'Notes'}")
print("-"*80)
for name, tokens, notes in comparisons:
    tokens_str = f"{tokens:,}" if tokens < 1_000_000 else f"{tokens/1_000_000:.1f}M" if tokens < 1_000_000_000 else f"{tokens/1_000_000_000:.1f}B"
    print(f"{name:<30} {tokens_str:<20} {notes}")
print()

print("Our dataset is SMALL compared to modern LLMs, but:")
print("  ✓ Focused on reasoning and logic")
print("  ✓ High quality, curated examples")
print("  ✓ Perfect for 6-layer BDH model (small architecture)")
print("  ✓ Goal is neuron organization study, not production model")
print()

# Project Gutenberg book selection
print("="*80)
print("PROJECT GUTENBERG BOOK SELECTION")
print("="*80)
print()
print("PROPOSED BOOKS (diverse reasoning contexts):")
print()

books = [
    {
        'title': 'Pride and Prejudice',
        'author': 'Jane Austen',
        'gutenberg_id': 1342,
        'category': 'Fiction - Social Reasoning',
        'why': 'Character motivations, social dynamics, inference'
    },
    {
        'title': 'The Adventures of Sherlock Holmes',
        'author': 'Arthur Conan Doyle',
        'gutenberg_id': 1661,
        'category': 'Fiction - Deductive Reasoning',
        'why': 'Logical deduction, evidence-based reasoning'
    },
    {
        'title': "Alice's Adventures in Wonderland",
        'author': 'Lewis Carroll',
        'gutenberg_id': 11,
        'category': 'Fiction - Logical Paradoxes',
        'why': 'Paradoxes, wordplay, logical puzzles'
    },
    {
        'title': 'Moby Dick',
        'author': 'Herman Melville',
        'gutenberg_id': 2701,
        'category': 'Fiction - Narrative Reasoning',
        'why': 'Complex narrative, symbolism, long-form reasoning'
    },
    {
        'title': 'The Republic',
        'author': 'Plato',
        'gutenberg_id': 1497,
        'category': 'Philosophy - Dialectic',
        'why': 'Socratic method, logical argumentation'
    },
    {
        'title': 'Meditations',
        'author': 'Marcus Aurelius',
        'gutenberg_id': 2680,
        'category': 'Philosophy - Practical Reasoning',
        'why': 'Ethical reasoning, practical wisdom'
    },
    {
        'title': 'The Origin of Species',
        'author': 'Charles Darwin',
        'gutenberg_id': 1228,
        'category': 'Science - Inductive Reasoning',
        'why': 'Evidence gathering, theory formation, scientific method'
    },
    {
        'title': 'Relativity: The Special and General Theory',
        'author': 'Albert Einstein',
        'gutenberg_id': 5001,
        'category': 'Science - Theoretical Reasoning',
        'why': 'Abstract reasoning, thought experiments'
    },
    {
        'title': 'The Adventures of Tom Sawyer',
        'author': 'Mark Twain',
        'gutenberg_id': 74,
        'category': 'Fiction - Problem Solving',
        'why': 'Creative problem solving, American vernacular'
    },
    {
        'title': 'A Tale of Two Cities',
        'author': 'Charles Dickens',
        'gutenberg_id': 98,
        'category': 'Fiction - Historical Reasoning',
        'why': 'Historical context, moral dilemmas'
    },
]

print(f"{'Title':<45} {'Category':<35} {'ID'}")
print("-"*80)
for book in books:
    print(f"{book['title']:<45} {book['category']:<35} {book['gutenberg_id']}")

print()
print("REASONING COVERAGE:")
print("  • Deductive reasoning: Sherlock Holmes, Plato")
print("  • Inductive reasoning: Darwin")
print("  • Social reasoning: Austen, Dickens")
print("  • Logical paradoxes: Carroll")
print("  • Scientific reasoning: Darwin, Einstein")
print("  • Ethical reasoning: Marcus Aurelius, Dickens")
print("  • Narrative reasoning: Melville, Twain")
print()

print("SAMPLING STRATEGY:")
print("  • Take ~50 passages per book = 500 total passages")
print("  • Each passage ~256 tokens (one training example)")
print("  • Sample from different parts of each book")
print("  • Preserve chapter/section context")
print()

# Estimate book tokens
print("="*80)
print("PROJECT GUTENBERG TOKEN ESTIMATE")
print("="*80)
print()

avg_book_tokens = 100_000  # Typical book is ~100K tokens
total_book_tokens = len(books) * avg_book_tokens

print(f"Books selected: {len(books)}")
print(f"Average tokens per book: ~{avg_book_tokens:,}")
print(f"Total tokens available: ~{total_book_tokens:,} ({total_book_tokens/1e6:.1f}M)")
print()
print(f"We need: 500 passages × 256 tokens = {500 * 256:,} tokens")
print(f"Sample rate: {500 * 256 / total_book_tokens * 100:.2f}% of available text")
print()
print("This gives us diverse sampling across all books without exhausting any single book.")
print()
