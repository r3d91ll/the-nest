"""
Memory-Efficient Balanced Multi-Domain Dataloader

Loads data on-demand instead of loading all into memory
"""

import random
import torch
from pathlib import Path
from typing import Dict, List, Tuple
import linecache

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


class MemoryEfficientDataset:
    """Dataset that loads data on-demand to save memory"""

    def __init__(self, split='train', seed=42):
        self.split = split
        self.seed = seed
        random.seed(seed)

        # Store file paths and line counts instead of loading data
        self.benchmarks: Dict[str, Dict] = {}
        self.load_file_info()

        self.total_examples = sum(info['count'] for info in self.benchmarks.values())

        print(f"\n{'='*80}")
        print(f"Memory-Efficient Multi-Domain Dataset ({split})")
        print(f"{'='*80}")
        for name, info in self.benchmarks.items():
            print(f"  {name:<20} {info['count']:>6} examples")
        print(f"{'='*80}")
        print(f"  TOTAL: {self.total_examples:>6} examples across {len(self.benchmarks)} domains")
        print(f"{'='*80}\n")

    def load_file_info(self):
        """Load file paths and count problems without loading content"""
        for benchmark in BALANCED_DOMAINS:
            file_path = PROCESSED_DIR / benchmark / f"{self.split}.txt"

            if not file_path.exists():
                continue

            # Count problems by counting END markers
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()

            if benchmark == 'MATH':
                count = content.count("=== End ===")
            elif benchmark == 'arc':
                # ARC: estimate from file size
                lines = content.count('\n')
                count = lines // 30  # Rough estimate
            else:
                count = content.count("=== END PROBLEM ===")

            if count > 0:
                self.benchmarks[benchmark] = {
                    'path': file_path,
                    'count': count,
                    'delimiter': '=== End ===' if benchmark == 'MATH' else '=== END PROBLEM ==='
                }

    def get_problem(self, benchmark: str, index: int) -> str:
        """Get a specific problem from a benchmark"""
        info = self.benchmarks[benchmark]
        file_path = info['path']

        # Read file and extract problem
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()

        if benchmark == 'MATH':
            problems = content.split("=== Problem ")[1:]
            problems = [f"=== Problem {p}" for p in problems]
        elif benchmark == 'arc':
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

        if index < len(problems):
            return problems[index]
        return problems[0] if problems else ""

    def sample_uniform(self, num_samples: int) -> List[Tuple[str, str]]:
        """Uniform sampling across domains with on-demand loading"""
        samples = []
        domain_names = list(self.benchmarks.keys())

        for _ in range(num_samples):
            # Uniform sampling: randomly choose domain
            domain = random.choice(domain_names)

            # Randomly choose problem index from that domain
            max_index = self.benchmarks[domain]['count']
            index = random.randint(0, max_index - 1)

            # Load problem on-demand
            problem = self.get_problem(domain, index)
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


def create_efficient_loader(split='train', batch_size=32, block_size=512, seed=42):
    """Create memory-efficient multi-domain dataloader"""
    dataset = MemoryEfficientDataset(split=split, seed=seed)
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
    print("TESTING MEMORY-EFFICIENT DATALOADER")
    print("="*80)

    train_dataset, tokenizer, get_batch = create_efficient_loader(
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
    print("\n✓ Memory-efficient dataloader ready!")
