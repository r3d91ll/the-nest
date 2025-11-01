"""
Multi-Domain Dataloader with Uniform Sampling

Loads 8 diverse benchmarks and samples uniformly across domains:
1. GSM8K - Grade School Math
2. MATH - Competition Math
3. ARC - Abstract Reasoning
4. MBPP - Python Programming
5. ETHICS - Moral Reasoning
6. Logic Reasoning - Logical Reasoning
7. LSAT - Law School Reasoning
8. FOLIO - First-Order Logic

Strategy:
- Uniform sampling: Each batch has equal probability of sampling from each domain
- Preserves native formats (LaTeX, Python, grids, text)
- 20/80 train/test split for out-of-distribution evaluation
"""

import random
import torch
from pathlib import Path
from typing import Dict, List, Tuple
import re

# Core benchmarks (excluding deprecated humaneval and prontoqa)
CORE_BENCHMARKS = [
    'gsm8k',
    'MATH',
    'arc',
    'mbpp',
    'ethics',
    'logic_reasoning',
    'lsat',
    'folio'
]

PROCESSED_DIR = Path("experiments/reasoning_engine/data/processed")


class MultiDomainDataset:
    """Dataset that uniformly samples from multiple domains"""

    def __init__(self, split='train', seed=42):
        """
        Args:
            split: 'train' or 'test'
            seed: Random seed for reproducibility
        """
        self.split = split
        self.seed = seed
        random.seed(seed)

        # Load all benchmarks
        self.benchmarks: Dict[str, List[str]] = {}
        self.load_all_benchmarks()

        # Compute total size
        self.total_examples = sum(len(problems) for problems in self.benchmarks.values())

        print(f"\n{'='*80}")
        print(f"Multi-Domain Dataset ({split})")
        print(f"{'='*80}")
        for name, problems in self.benchmarks.items():
            print(f"  {name:<20} {len(problems):>6} examples")
        print(f"{'='*80}")
        print(f"  TOTAL: {self.total_examples:>6} examples across {len(self.benchmarks)} domains")
        print(f"{'='*80}\n")

    def load_all_benchmarks(self):
        """Load all core benchmarks"""
        for benchmark in CORE_BENCHMARKS:
            file_path = PROCESSED_DIR / benchmark / f"{self.split}.txt"

            if not file_path.exists():
                print(f"⚠ Warning: {file_path} not found, skipping {benchmark}")
                continue

            problems = self.load_benchmark(file_path, benchmark)
            if problems:
                self.benchmarks[benchmark] = problems

    def load_benchmark(self, file_path: Path, benchmark_name: str) -> List[str]:
        """Load problems from a benchmark file"""
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()

        # Different benchmarks use different delimiters
        if benchmark_name in ['MATH']:
            # MATH uses "=== End ==="
            problems = content.split("=== Problem ")[1:]  # Skip empty first element
            problems = [f"=== Problem {p}" for p in problems]

        elif benchmark_name in ['arc']:
            # ARC has continuous format - split by blank lines or use fixed chunks
            # For now, split into chunks of ~30 lines (typical ARC problem size)
            lines = [l for l in content.split('\n') if l.strip()]
            chunk_size = 30
            problems = []
            for i in range(0, len(lines), chunk_size):
                chunk = '\n'.join(lines[i:i+chunk_size])
                if chunk.strip():
                    problems.append(chunk)

        else:
            # Most benchmarks use "=== END PROBLEM ==="
            problems = content.split("=== PROBLEM ")[1:]  # Skip empty first element
            problems = [f"=== PROBLEM {p}" for p in problems]

        return [p for p in problems if p.strip()]

    def sample_uniform(self, num_samples: int) -> List[Tuple[str, str]]:
        """
        Sample uniformly across domains

        Returns:
            List of (domain_name, problem_text) tuples
        """
        samples = []
        domain_names = list(self.benchmarks.keys())

        for _ in range(num_samples):
            # Uniform sampling: randomly choose domain
            domain = random.choice(domain_names)

            # Randomly choose problem from that domain
            problem = random.choice(self.benchmarks[domain])

            samples.append((domain, problem))

        return samples

    def get_batch(self, batch_size: int) -> Tuple[List[str], List[str]]:
        """
        Get a batch with uniform domain sampling

        Returns:
            (domains, problems): Lists of domain names and problem texts
        """
        samples = self.sample_uniform(batch_size)
        domains = [s[0] for s in samples]
        problems = [s[1] for s in samples]
        return domains, problems


class MultiDomainTokenizer:
    """Simple character-level tokenizer for multi-domain text"""

    def __init__(self, vocab_size=256):
        """
        Args:
            vocab_size: Size of vocabulary (256 for byte-level)
        """
        self.vocab_size = vocab_size

    def encode(self, text: str, max_length: int = 512) -> torch.Tensor:
        """
        Encode text to token IDs

        Args:
            text: Input text
            max_length: Maximum sequence length

        Returns:
            Token IDs tensor of shape (max_length,)
        """
        # Byte-level encoding
        bytes_list = list(text.encode('utf-8', errors='ignore'))[:max_length]

        # Pad to max_length
        if len(bytes_list) < max_length:
            bytes_list += [0] * (max_length - len(bytes_list))

        return torch.tensor(bytes_list, dtype=torch.long)

    def decode(self, tokens: torch.Tensor) -> str:
        """
        Decode token IDs to text

        Args:
            tokens: Token IDs tensor

        Returns:
            Decoded text
        """
        bytes_list = tokens.tolist()
        # Remove padding (0s)
        bytes_list = [b for b in bytes_list if b > 0]

        try:
            return bytes(bytes_list).decode('utf-8', errors='ignore')
        except:
            return ""


def create_multi_domain_loader(split='train', batch_size=32, block_size=512, seed=42):
    """
    Create a multi-domain data loader

    Args:
        split: 'train' or 'test'
        batch_size: Number of examples per batch
        block_size: Maximum sequence length
        seed: Random seed

    Returns:
        dataset, tokenizer, get_batch function
    """
    dataset = MultiDomainDataset(split=split, seed=seed)
    tokenizer = MultiDomainTokenizer()

    def get_batch():
        """Get a batch of data as tensors"""
        domains, problems = dataset.get_batch(batch_size)

        # Tokenize all problems
        x_list = []
        y_list = []

        for problem in problems:
            # Encode problem
            tokens = tokenizer.encode(problem, max_length=block_size + 1)

            # Split into input (x) and target (y)
            x = tokens[:-1]  # All but last token
            y = tokens[1:]   # All but first token

            x_list.append(x)
            y_list.append(y)

        # Stack into batches
        x_batch = torch.stack(x_list)  # (batch_size, block_size)
        y_batch = torch.stack(y_list)  # (batch_size, block_size)

        return x_batch, y_batch

    return dataset, tokenizer, get_batch


def test_dataloader():
    """Test the multi-domain dataloader"""
    print("="*80)
    print("TESTING MULTI-DOMAIN DATALOADER")
    print("="*80)

    # Create train loader
    train_dataset, tokenizer, get_batch = create_multi_domain_loader(
        split='train',
        batch_size=4,
        block_size=256,
        seed=42
    )

    # Get a batch
    print("\n📦 Getting batch of 4 examples...")
    x, y = get_batch()

    print(f"\nBatch shapes:")
    print(f"  x (input):  {x.shape}")
    print(f"  y (target): {y.shape}")

    # Decode and show examples
    print("\n📖 Sample examples from batch:")
    for i in range(min(2, x.shape[0])):
        text = tokenizer.decode(x[i])
        # Show first 200 chars
        preview = text[:200].replace('\n', ' ')
        print(f"\n  Example {i+1}: {preview}...")

    # Test uniform sampling
    print("\n📊 Testing uniform sampling (1000 samples):")
    samples = train_dataset.sample_uniform(1000)
    domain_counts = {}
    for domain, _ in samples:
        domain_counts[domain] = domain_counts.get(domain, 0) + 1

    print("\nDomain distribution:")
    for domain, count in sorted(domain_counts.items()):
        pct = 100 * count / 1000
        print(f"  {domain:<20} {count:>4} ({pct:>5.1f}%)")

    expected_per_domain = 1000 / len(train_dataset.benchmarks)
    print(f"\nExpected per domain (uniform): {expected_per_domain:.1f} ({100/len(train_dataset.benchmarks):.1f}%)")

    print("\n✓ Dataloader test complete!")


if __name__ == "__main__":
    test_dataloader()
