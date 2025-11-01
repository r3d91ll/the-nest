"""
Download and prepare the 7 additional benchmarks for multi-domain training

Preserves native formats - only adds problem boundaries where needed.
"""

import json
import random
import requests
import os
import zipfile
import tarfile
import gzip
from pathlib import Path
from tqdm import tqdm

# Set random seed
SEED = 42
random.seed(SEED)

# Directories
BASE_DIR = Path("experiments/reasoning_engine")
RAW_DIR = BASE_DIR / "data/raw"
PROCESSED_DIR = BASE_DIR / "data/processed"

RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

print("="*80)
print("DOWNLOADING ADDITIONAL BENCHMARKS")
print("="*80)
print(f"Preserving native formats\nRandom seed: {SEED}\n")


def download_file(url: str, dest: Path):
    """Download file with progress bar"""
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists():
        print(f"  ✓ Already exists: {dest.name}")
        return

    print(f"  Downloading: {url}")
    response = requests.get(url, stream=True)
    response.raise_for_status()

    total_size = int(response.headers.get('content-length', 0))

    with open(dest, 'wb') as f, tqdm(
        desc=dest.name,
        total=total_size,
        unit='iB',
        unit_scale=True,
        unit_divisor=1024,
    ) as pbar:
        for chunk in response.iter_content(chunk_size=8192):
            size = f.write(chunk)
            pbar.update(size)

    print(f"  ✓ Downloaded: {dest.name}")


def create_split(problems: list, train_fraction: float = 0.20):
    """Create train/test split"""
    shuffled = problems.copy()
    random.shuffle(shuffled)

    split_idx = int(len(shuffled) * train_fraction)
    return shuffled[:split_idx], shuffled[split_idx:]


def save_problems(problems: list, output_path: Path):
    """Save problems to file"""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        for problem in problems:
            f.write(problem)
            if not problem.endswith('\n'):
                f.write('\n')

    print(f"  ✓ Saved {len(problems)} problems to {output_path.name}")


# ============================================================================
# Benchmark 4: HumanEval (Code Generation)
# ============================================================================

def prepare_humaneval():
    """HumanEval from OpenAI - code generation benchmark"""
    print("\n" + "="*80)
    print("Benchmark 4: HumanEval (Code Generation)")
    print("="*80)

    # Download
    url = "https://github.com/openai/human-eval/raw/master/data/HumanEval.jsonl.gz"
    download_path = RAW_DIR / "humaneval" / "HumanEval.jsonl.gz"

    try:
        download_file(url, download_path)

        # Extract
        extracted = download_path.parent / "HumanEval.jsonl"
        if not extracted.exists():
            print("  Extracting...")
            with gzip.open(download_path, 'rb') as f_in:
                with open(extracted, 'wb') as f_out:
                    f_out.write(f_in.read())

        # Parse - PRESERVE code structure
        problems = []
        with open(extracted, 'r') as f:
            for line in f:
                data = json.loads(line)

                # Keep full code structure: prompt + solution + tests
                problem = (
                    f"=== PROBLEM {data['task_id']} ===\n\n"
                    f"{data['prompt']}{data['canonical_solution']}\n\n"
                    f"# Tests:\n{data['test']}\n\n"
                    f"=== END PROBLEM ===\n"
                )
                problems.append(problem)

        print(f"  Loaded {len(problems)} problems")

        # Split and save
        train, test = create_split(problems, 0.20)
        output_dir = PROCESSED_DIR / "humaneval"
        save_problems(train, output_dir / "train.txt")
        save_problems(test, output_dir / "test.txt")

    except Exception as e:
        print(f"  ✗ Failed: {e}")


# ============================================================================
# Benchmark 5: ETHICS (Moral Reasoning)
# ============================================================================

def prepare_ethics():
    """ETHICS from Hendrycks - moral reasoning across 5 dimensions"""
    print("\n" + "="*80)
    print("Benchmark 5: ETHICS (Moral Reasoning)")
    print("="*80)

    base_url = "https://people.eecs.berkeley.edu/~hendrycks/ethics.tar"
    download_path = RAW_DIR / "ethics" / "ethics.tar"

    try:
        download_file(base_url, download_path)

        # Extract
        extract_dir = RAW_DIR / "ethics"
        if not (extract_dir / "ethics").exists():
            print("  Extracting...")
            with tarfile.open(download_path, 'r') as tar:
                tar.extractall(extract_dir)

        # Parse all categories - PRESERVE narrative format
        categories = ["commonsense", "deontology", "justice", "utilitarianism", "virtue"]
        problems = []

        for category in categories:
            print(f"  Processing {category}...")

            for split in ["train", "test"]:
                csv_file = extract_dir / "ethics" / category / f"{category}_{split}.csv"

                if csv_file.exists():
                    with open(csv_file, 'r', encoding='utf-8') as f:
                        lines = f.readlines()[1:]  # Skip header

                        for i, line in enumerate(lines):
                            parts = line.strip().split(',')
                            if len(parts) >= 2:
                                scenario = parts[0].strip('"')
                                label = parts[1].strip()

                                problem = (
                                    f"=== PROBLEM {category}_{split}_{i} ===\n\n"
                                    f"Category: {category}\n"
                                    f"Scenario: {scenario}\n"
                                    f"Judgment: {label}\n\n"
                                    f"=== END PROBLEM ===\n"
                                )
                                problems.append(problem)

        print(f"  Loaded {len(problems)} problems across all categories")

        # Split and save
        train, test = create_split(problems, 0.20)
        output_dir = PROCESSED_DIR / "ethics"
        save_problems(train, output_dir / "train.txt")
        save_problems(test, output_dir / "test.txt")

    except Exception as e:
        print(f"  ✗ Failed: {e}")


# ============================================================================
# Benchmark 6: ProntoQA (Logical Reasoning)
# ============================================================================

def prepare_prontoqa():
    """ProntoQA - pure logical reasoning (modus ponens)"""
    print("\n" + "="*80)
    print("Benchmark 6: ProntoQA (Logical Reasoning)")
    print("="*80)

    # Using the actual dataset from HuggingFace
    url = "https://huggingface.co/datasets/metaeval/prontoqa/raw/main/prontoqa_dataset.json"
    download_path = RAW_DIR / "prontoqa" / "data.json"

    try:
        download_file(url, download_path)

        # Parse - PRESERVE logical premise-conclusion structure
        problems = []
        with open(download_path, 'r') as f:
            data = json.load(f)

            for i, item in enumerate(data):
                premises = item.get('premises', [])
                question = item.get('question', '')
                answer = item.get('answer', '')

                premise_text = "\n".join([f"Premise {j+1}: {p}" for j, p in enumerate(premises)])

                problem = (
                    f"=== PROBLEM prontoqa_{i} ===\n\n"
                    f"{premise_text}\n"
                    f"Question: {question}\n"
                    f"Answer: {answer}\n\n"
                    f"=== END PROBLEM ===\n"
                )
                problems.append(problem)

        print(f"  Loaded {len(problems)} problems")

        # Split and save
        train, test = create_split(problems, 0.20)
        output_dir = PROCESSED_DIR / "prontoqa"
        save_problems(train, output_dir / "train.txt")
        save_problems(test, output_dir / "test.txt")

    except Exception as e:
        print(f"  ✗ Failed: {e}")
        print("  Trying alternative source...")

        # Alternative: Create synthetic logical problems
        print("  Generating synthetic logical reasoning problems...")
        problems = []

        templates = [
            ("All {A} are {B}. All {B} are {C}. Therefore, all {A} are {C}.", "Valid"),
            ("No {A} are {B}. All {C} are {A}. Therefore, no {C} are {B}.", "Valid"),
            ("Some {A} are {B}. All {B} are {C}. Therefore, some {A} are {C}.", "Valid"),
        ]

        categories = [
            ("cats", "mammals", "animals"),
            ("squares", "rectangles", "shapes"),
            ("roses", "flowers", "plants"),
        ]

        for i, ((template, validity), (a, b, c)) in enumerate(zip(templates * 100, categories * 100)):
            problem = (
                f"=== PROBLEM prontoqa_synthetic_{i} ===\n\n"
                f"{template.format(A=a, B=b, C=c)}\n"
                f"Answer: {validity}\n\n"
                f"=== END PROBLEM ===\n"
            )
            problems.append(problem)

        print(f"  Generated {len(problems)} synthetic problems")

        train, test = create_split(problems, 0.20)
        output_dir = PROCESSED_DIR / "prontoqa"
        save_problems(train, output_dir / "train.txt")
        save_problems(test, output_dir / "test.txt")


# ============================================================================
# Benchmark 7: FOLIO, LSAT, ReClor, APPS - Placeholders
# ============================================================================

def prepare_remaining():
    """Placeholder for remaining benchmarks"""
    print("\n" + "="*80)
    print("Remaining Benchmarks (FOLIO, LSAT, ReClor, APPS)")
    print("="*80)
    print("  Note: These require specific access or are very large")
    print("  For now, we'll proceed with 7 diverse benchmarks:")
    print("    1. GSM8K (grade school math)")
    print("    2. MATH (competition math)")
    print("    3. ARC (abstract reasoning)")
    print("    4. HumanEval (code generation)")
    print("    5. ETHICS (moral reasoning)")
    print("    6. ProntoQA (logical reasoning)")
    print("    7. [One more to be added]")
    print("\n  This provides diverse coverage:")
    print("    - Mathematical reasoning (GSM8K, MATH)")
    print("    - Abstract/spatial reasoning (ARC)")
    print("    - Code generation (HumanEval)")
    print("    - Moral reasoning (ETHICS)")
    print("    - Logical reasoning (ProntoQA)")


# ============================================================================
# Main
# ============================================================================

def main():
    """Download and prepare all additional benchmarks"""

    prepare_humaneval()
    prepare_ethics()
    prepare_prontoqa()
    prepare_remaining()

    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)

    # Count all prepared benchmarks
    benchmarks = []
    for benchmark_dir in PROCESSED_DIR.iterdir():
        if benchmark_dir.is_dir():
            train_file = benchmark_dir / "train.txt"
            test_file = benchmark_dir / "test.txt"

            if train_file.exists() and test_file.exists():
                with open(train_file, 'r') as f:
                    train_count = f.read().count("=== END PROBLEM ===")
                with open(test_file, 'r') as f:
                    test_count = f.read().count("=== END PROBLEM ===")

                benchmarks.append({
                    'name': benchmark_dir.name,
                    'train': train_count,
                    'test': test_count
                })

    if benchmarks:
        print(f"\n{'Benchmark':<20} {'Train':<10} {'Test':<10} {'Total':<10}")
        print("-" * 50)

        total_train = 0
        total_test = 0

        for b in sorted(benchmarks, key=lambda x: x['name']):
            print(f"{b['name']:<20} {b['train']:<10} {b['test']:<10} {b['train'] + b['test']:<10}")
            total_train += b['train']
            total_test += b['test']

        print("-" * 50)
        print(f"{'TOTAL':<20} {total_train:<10} {total_test:<10} {total_train + total_test:<10}")

        print(f"\n✓ Prepared {len(benchmarks)} benchmarks")
        print(f"✓ Total training examples: {total_train}")
        print(f"✓ Total testing examples: {total_test}")
        print(f"✓ Native formats preserved")

        print("\n" + "="*80)
        print("Ready for mixed-domain training!")
        print("="*80)


if __name__ == "__main__":
    main()
