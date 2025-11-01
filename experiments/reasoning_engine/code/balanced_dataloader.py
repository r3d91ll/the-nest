"""
Balanced Multi-Domain Dataloader

8 domains with strong reasoning emphasis:
1. MATH - Competition Mathematics
2. GSM8K - Grade School Math
3. ARC - Abstract Visual Reasoning
4. Logic Reasoning - Syllogisms & Conditionals
5. LSAT - Law School Analytical
6. FOLIO - First-Order Logic
7. MBPP - Programming/Algorithms
8. Gutenberg - Literature & Narrative
"""

import random
import torch
from pathlib import Path
from typing import Dict, List, Tuple

# Balanced domains
BALANCED_DOMAINS = [
    'MATH',
    'gsm8k_balanced',
    'arc',
    'logic_reasoning',
    'lsat',
    'folio',
    'mbpp',
    'gutenberg'
]

# Handle relative paths from different working directories
import os
if os.path.exists("experiments/reasoning_engine/data/processed"):
    PROCESSED_DIR = Path("experiments/reasoning_engine/data/processed")
else:
    # Running from code/ directory
    PROCESSED_DIR = Path("../data/processed")


class BalancedMultiDomainDataset:
    """Dataset with balanced sampling across 8 domains"""

    def __init__(self, split='train', seed=42):
        self.split = split
        self.seed = seed
        random.seed(seed)

        self.benchmarks: Dict[str, List[str]] = {}
        self.load_all_benchmarks()

        self.total_examples = sum(len(problems) for problems in self.benchmarks.values())

        print(f"\n{'='*80}")
        print(f"Balanced Multi-Domain Dataset ({split})")
        print(f"{'='*80}")
        for name, problems in self.benchmarks.items():
            print(f"  {name:<20} {len(problems):>6} examples")
        print(f"{'='*80}")
        print(f"  TOTAL: {self.total_examples:>6} examples across {len(self.benchmarks)} domains")
        print(f"{'='*80}\n")

    def load_all_benchmarks(self):
        """Load all balanced domains"""
        for benchmark in BALANCED_DOMAINS:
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

        if benchmark_name in ['MATH']:
            problems = content.split("=== Problem ")[1:]
            problems = [f"=== Problem {p}" for p in problems]
        elif benchmark_name in ['arc']:
            lines = [l for l in content.split('\n') if l.strip()]
            chunk_size = 30
            problems = []
            for i in range(0, len(lines), chunk_size):
                chunk = '\n'.join(lines[i:i+chunk_size])
                if chunk.strip():
                    problems.append(chunk)
        else:
            problems = content.split("=== PROBLEM ")[1:]
            problems = [f"=== PROBLEM {p}" for p in problems]

        return [p for p in problems if p.strip()]

    def sample_uniform(self, num_samples: int) -> List[Tuple[str, str]]:
        """Uniform sampling across domains"""
        samples = []
        domain_names = list(self.benchmarks.keys())

        for _ in range(num_samples):
            domain = random.choice(domain_names)
            problem = random.choice(self.benchmarks[domain])
            samples.append((domain, problem))

        return samples

    def get_batch(self, batch_size: int) -> Tuple[List[str], List[str]]:
        """Get batch with uniform domain sampling"""
        samples = self.sample_uniform(batch_size)
        domains = [s[0] for s in samples]
        problems = [s[1] for s in samples]
        return domains, problems


class MultiDomainTokenizer:
    """Byte-level tokenizer"""

    def __init__(self, vocab_size=256):
        self.vocab_size = vocab_size

    def encode(self, text: str, max_length: int = 512) -> torch.Tensor:
        """Encode text to token IDs"""
        bytes_list = list(text.encode('utf-8', errors='ignore'))[:max_length]
        if len(bytes_list) < max_length:
            bytes_list += [0] * (max_length - len(bytes_list))
        return torch.tensor(bytes_list, dtype=torch.long)

    def decode(self, tokens: torch.Tensor) -> str:
        """Decode token IDs to text"""
        bytes_list = [b for b in tokens.tolist() if b > 0]
        try:
            return bytes(bytes_list).decode('utf-8', errors='ignore')
        except:
            return ""


def create_balanced_loader(split='train', batch_size=32, block_size=512, seed=42):
    """Create balanced multi-domain dataloader"""
    dataset = BalancedMultiDomainDataset(split=split, seed=seed)
    tokenizer = MultiDomainTokenizer()

    def get_batch():
        domains, problems = dataset.get_batch(batch_size)
        x_list, y_list = [], []

        for problem in problems:
            tokens = tokenizer.encode(problem, max_length=block_size + 1)
            x = tokens[:-1]
            y = tokens[1:]
            x_list.append(x)
            y_list.append(y)

        x_batch = torch.stack(x_list)
        y_batch = torch.stack(y_list)
        return x_batch, y_batch

    return dataset, tokenizer, get_batch


if __name__ == "__main__":
    print("="*80)
    print("TESTING BALANCED DATALOADER")
    print("="*80)

    train_dataset, tokenizer, get_batch = create_balanced_loader(
        split='train', batch_size=4, block_size=256, seed=42
    )

    x, y = get_batch()
    print(f"\nBatch shapes: x={x.shape}, y={y.shape}")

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

    print(f"\nExpected: ~{1000/len(train_dataset.benchmarks):.1f} per domain (12.5%)")
    print("\n✓ Balanced dataloader ready!")
