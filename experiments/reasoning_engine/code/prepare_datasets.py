"""
Dataset Preparation for Multi-Domain Reasoning Engine

Downloads and prepares 10 training benchmarks + 8 reserved benchmarks.
PRESERVES NATIVE FORMATS - only adds problem boundary markers.

Philosophy: Format diversity teaches robustness. Don't normalize away
the natural structure of mathematical notation, code, logic, etc.
"""

import json
import random
import requests
import zipfile
import tarfile
from pathlib import Path
from typing import List, Dict, Tuple
import sys

# Set random seed for reproducibility
SEED = 42
random.seed(SEED)

# Directories
BASE_DIR = Path("experiments/reasoning_engine")
RAW_DIR = BASE_DIR / "data/raw"
PROCESSED_DIR = BASE_DIR / "data/processed"
TRAINING_DATASETS_DIR = Path("training-datasets")

# Problem boundary markers - use existing formats where available
# Existing datasets use: === PROBLEM [id] === ... === END PROBLEM ===
# New datasets will use similar structure

print("="*80)
print("MULTI-DOMAIN REASONING ENGINE - DATASET PREPARATION")
print("="*80)
print(f"\nPreserving native formats for each benchmark")
print(f"Only adding boundary marker: {END_MARKER}")
print(f"Random seed: {SEED}\n")


# ============================================================================
# Utility Functions
# ============================================================================

def download_file(url: str, dest_path: Path):
    """Download file from URL to destination"""
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    if dest_path.exists():
        print(f"  ✓ Already exists: {dest_path.name}")
        return

    print(f"  Downloading: {url}")
    response = requests.get(url, stream=True)
    response.raise_for_status()

    with open(dest_path, 'wb') as f:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)

    print(f"  ✓ Downloaded: {dest_path.name}")


def extract_archive(archive_path: Path, extract_to: Path):
    """Extract zip or tar archive"""
    extract_to.mkdir(parents=True, exist_ok=True)

    if archive_path.suffix == '.zip':
        with zipfile.ZipFile(archive_path, 'r') as zip_ref:
            zip_ref.extractall(extract_to)
    elif archive_path.suffix in ['.tar', '.gz', '.tgz']:
        with tarfile.open(archive_path, 'r:*') as tar_ref:
            tar_ref.extractall(extract_to)

    print(f"  ✓ Extracted: {archive_path.name}")


def create_split(problems: List[str], train_fraction: float = 0.20) -> Tuple[List[str], List[str]]:
    """
    Create train/test split

    Args:
        problems: List of problem strings (in native format + END_MARKER)
        train_fraction: Fraction for training (default 0.20 = 20%)

    Returns:
        (train_problems, test_problems)
    """
    shuffled = problems.copy()
    random.shuffle(shuffled)

    split_idx = int(len(shuffled) * train_fraction)
    train = shuffled[:split_idx]
    test = shuffled[split_idx:]

    return train, test


def save_problems(problems: List[str], output_path: Path):
    """Save problems to file (byte-level text)"""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        for problem in problems:
            f.write(problem)
            if not problem.endswith('\n'):
                f.write('\n')

    print(f"  ✓ Saved {len(problems)} problems to {output_path}")


# ============================================================================
# Benchmark 1: GSM8K (Already Downloaded)
# ============================================================================

def prepare_gsm8k():
    """Prepare GSM8K - Grade school math word problems"""
    print("\n" + "="*80)
    print("Benchmark 1: GSM8K (Grade School Math)")
    print("="*80)

    source_dir = TRAINING_DATASETS_DIR / "gsm8k"

    if not source_dir.exists():
        print("  ✗ GSM8K not found in training-datasets/")
        return

    # GSM8K format: {"question": "...", "answer": "..."}
    # Preserve natural format: question + answer in plain text

    train_file = source_dir / "train.jsonl"
    test_file = source_dir / "test.jsonl"

    problems = []

    # Load training data
    if train_file.exists():
        with open(train_file, 'r') as f:
            for line in f:
                data = json.loads(line)
                # Keep natural Q&A format
                problem = f"{data['question']}\n{data['answer']}{END_MARKER}"
                problems.append(problem)

    # Load test data
    if test_file.exists():
        with open(test_file, 'r') as f:
            for line in f:
                data = json.loads(line)
                problem = f"{data['question']}\n{data['answer']}{END_MARKER}"
                problems.append(problem)

    print(f"  Loaded {len(problems)} problems")

    # Create 20/80 split
    train, test = create_split(problems, train_fraction=0.20)

    # Save
    output_dir = PROCESSED_DIR / "gsm8k"
    save_problems(train, output_dir / "train.txt")
    save_problems(test, output_dir / "test.txt")


# ============================================================================
# Benchmark 2: MATH (Already Downloaded)
# ============================================================================

def prepare_math():
    """Prepare MATH - Competition mathematics"""
    print("\n" + "="*80)
    print("Benchmark 2: MATH (Competition Mathematics)")
    print("="*80)

    source_dir = TRAINING_DATASETS_DIR / "MATH"

    if not source_dir.exists():
        print("  ✗ MATH not found in training-datasets/")
        return

    # MATH format: {"problem": "...", "solution": "...", "level": "...", "type": "..."}
    # PRESERVE LaTeX formatting - this is critical for mathematical reasoning

    train_file = source_dir / "train.txt"

    problems = []

    if train_file.exists():
        with open(train_file, 'r') as f:
            for line in f:
                try:
                    data = json.loads(line)
                    # Keep LaTeX, keep problem structure
                    problem = f"{data['problem']}\n\n{data['solution']}{END_MARKER}"
                    problems.append(problem)
                except:
                    continue

    print(f"  Loaded {len(problems)} problems")

    # Create 20/80 split
    train, test = create_split(problems, train_fraction=0.20)

    # Save
    output_dir = PROCESSED_DIR / "MATH"
    save_problems(train, output_dir / "train.txt")
    save_problems(test, output_dir / "test.txt")


# ============================================================================
# Benchmark 3: ARC (Already Downloaded)
# ============================================================================

def prepare_arc():
    """Prepare ARC - Abstract reasoning"""
    print("\n" + "="*80)
    print("Benchmark 3: ARC (Abstract Reasoning)")
    print("="*80)

    source_dir = TRAINING_DATASETS_DIR / "arc"

    if not source_dir.exists():
        print("  ✗ ARC not found in training-datasets/")
        return

    # ARC format: Grid transformations in JSON
    # PRESERVE grid notation - spatial structure is meaningful

    train_file = source_dir / "train.txt"

    problems = []

    if train_file.exists():
        with open(train_file, 'r') as f:
            for line in f:
                try:
                    data = json.loads(line)
                    # Keep grid format as-is
                    problem = f"Input: {data['input']}\nOutput: {data['output']}{END_MARKER}"
                    problems.append(problem)
                except:
                    continue

    print(f"  Loaded {len(problems)} problems")

    # Create 20/80 split
    train, test = create_split(problems, train_fraction=0.20)

    # Save
    output_dir = PROCESSED_DIR / "arc"
    save_problems(train, output_dir / "train.txt")
    save_problems(test, output_dir / "test.txt")


# ============================================================================
# Benchmark 4: ProntoQA (Download)
# ============================================================================

def prepare_prontoqa():
    """Prepare ProntoQA - Pure logical reasoning"""
    print("\n" + "="*80)
    print("Benchmark 4: ProntoQA (Logical Reasoning)")
    print("="*80)

    # ProntoQA dataset from GitHub
    url = "https://raw.githubusercontent.com/asaparov/prontoqa/main/data/true_false_balanced.json"

    download_path = RAW_DIR / "prontoqa" / "data.json"
    download_file(url, download_path)

    # ProntoQA format: premises + question + answer
    # PRESERVE logical structure (premise-conclusion format)

    problems = []

    with open(download_path, 'r') as f:
        data = json.load(f)

        for item in data:
            # Keep natural logical format
            premises = "\n".join([f"Premise {i+1}: {p}" for i, p in enumerate(item.get('context', []))])
            question = item.get('question', '')
            answer = item.get('answer', '')

            problem = f"{premises}\nQuestion: {question}\nAnswer: {answer}{END_MARKER}"
            problems.append(problem)

    print(f"  Loaded {len(problems)} problems")

    # Create 20/80 split
    train, test = create_split(problems, train_fraction=0.20)

    # Save
    output_dir = PROCESSED_DIR / "prontoqa"
    save_problems(train, output_dir / "train.txt")
    save_problems(test, output_dir / "test.txt")


# ============================================================================
# Benchmark 5: ETHICS (Download)
# ============================================================================

def prepare_ethics():
    """Prepare ETHICS - Moral reasoning"""
    print("\n" + "="*80)
    print("Benchmark 5: ETHICS (Moral Reasoning)")
    print("="*80)

    # ETHICS dataset from Hendrycks
    base_url = "https://raw.githubusercontent.com/hendrycks/ethics/main"

    categories = ["justice", "deontology", "virtue", "utilitarianism", "commonsense"]
    problems = []

    for category in categories:
        print(f"  Downloading {category}...")

        for split in ["train", "test"]:
            url = f"{base_url}/{category}/{split}.jsonl"
            download_path = RAW_DIR / "ethics" / category / f"{split}.jsonl"

            try:
                download_file(url, download_path)

                # ETHICS format: scenario + label
                # PRESERVE narrative format - moral scenarios are naturally text-based

                with open(download_path, 'r') as f:
                    for line in f:
                        try:
                            data = json.loads(line)
                            scenario = data.get('input', data.get('scenario', ''))
                            label = data.get('label', data.get('output', ''))

                            problem = f"Scenario: {scenario}\nJudgment: {label}{END_MARKER}"
                            problems.append(problem)
                        except:
                            continue
            except Exception as e:
                print(f"  ⚠ Failed to download {category}/{split}: {e}")

    print(f"  Loaded {len(problems)} problems across all categories")

    # Create 20/80 split
    train, test = create_split(problems, train_fraction=0.20)

    # Save
    output_dir = PROCESSED_DIR / "ethics"
    save_problems(train, output_dir / "train.txt")
    save_problems(test, output_dir / "test.txt")


# ============================================================================
# Benchmark 6: HumanEval (Download)
# ============================================================================

def prepare_humaneval():
    """Prepare HumanEval - Code generation"""
    print("\n" + "="*80)
    print("Benchmark 6: HumanEval (Code Generation)")
    print("="*80)

    # HumanEval from OpenAI
    url = "https://github.com/openai/human-eval/raw/master/data/HumanEval.jsonl.gz"

    download_path = RAW_DIR / "humaneval" / "HumanEval.jsonl.gz"
    download_file(url, download_path)

    # Extract
    import gzip
    extracted_path = download_path.parent / "HumanEval.jsonl"
    with gzip.open(download_path, 'rb') as f_in:
        with open(extracted_path, 'wb') as f_out:
            f_out.write(f_in.read())

    # HumanEval format: prompt (with docstring) + canonical_solution + test
    # PRESERVE code structure - docstrings, type hints, indentation all meaningful

    problems = []

    with open(extracted_path, 'r') as f:
        for line in f:
            data = json.loads(line)

            # Keep full code structure
            prompt = data['prompt']
            solution = data['canonical_solution']
            test = data['test']

            # Natural code format: prompt + solution + tests
            problem = f"{prompt}{solution}\n\n# Tests:\n{test}{END_MARKER}"
            problems.append(problem)

    print(f"  Loaded {len(problems)} problems")

    # Create 20/80 split
    train, test = create_split(problems, train_fraction=0.20)

    # Save
    output_dir = PROCESSED_DIR / "humaneval"
    save_problems(train, output_dir / "train.txt")
    save_problems(test, output_dir / "test.txt")


# ============================================================================
# Benchmark 7: APPS (Download)
# ============================================================================

def prepare_apps():
    """Prepare APPS - Advanced programming problems"""
    print("\n" + "="*80)
    print("Benchmark 7: APPS (Advanced Programming)")
    print("="*80)

    print("  Note: APPS is a large dataset (~1.5GB)")
    print("  Downloading subset for computational efficiency...")

    # APPS dataset from Hendrycks - using introductory level only
    # Full dataset is very large, we'll use a representative subset

    url = "https://people.eecs.berkeley.edu/~hendrycks/APPS.tar.gz"
    download_path = RAW_DIR / "apps" / "APPS.tar.gz"

    print("  This may take several minutes...")
    download_file(url, download_path)

    # Extract
    extract_to = RAW_DIR / "apps"
    extract_archive(download_path, extract_to)

    # APPS format: problem description + solutions + tests
    # PRESERVE problem structure - competitive programming has specific format

    problems = []

    # Process introductory and interview levels only (skip competition for compute)
    levels = ["introductory", "interview"]

    for level in levels:
        level_dir = extract_to / "APPS" / "train" / level

        if not level_dir.exists():
            continue

        # Each problem is in its own directory
        for problem_dir in level_dir.iterdir():
            if not problem_dir.is_dir():
                continue

            try:
                # Load problem description
                question_file = problem_dir / "question.txt"
                if not question_file.exists():
                    continue

                with open(question_file, 'r') as f:
                    question = f.read()

                # Load solutions
                solutions_file = problem_dir / "solutions.json"
                if solutions_file.exists():
                    with open(solutions_file, 'r') as f:
                        solutions = json.load(f)

                    # Take first solution
                    if solutions:
                        solution = solutions[0]

                        # Keep natural competitive programming format
                        problem = f"Problem:\n{question}\n\nSolution:\n{solution}{END_MARKER}"
                        problems.append(problem)

                        # Limit problems per level for compute efficiency
                        if len(problems) >= 500:  # Cap at 500 problems
                            break

            except Exception as e:
                continue

            if len(problems) >= 500:
                break

    print(f"  Loaded {len(problems)} problems (subset)")

    # Create 20/80 split
    train, test = create_split(problems, train_fraction=0.20)

    # Save
    output_dir = PROCESSED_DIR / "apps"
    save_problems(train, output_dir / "train.txt")
    save_problems(test, output_dir / "test.txt")


# ============================================================================
# Additional Benchmarks (Placeholder - implement as needed)
# ============================================================================

def prepare_lsat():
    """Prepare LSAT - Law school reasoning"""
    print("\n" + "="*80)
    print("Benchmark: LSAT (Law School Reasoning)")
    print("="*80)
    print("  ⚠ Implementation needed - LSAT dataset requires specific access")
    print("  Skipping for now...")


def prepare_folio():
    """Prepare FOLIO - First-order logic"""
    print("\n" + "="*80)
    print("Benchmark: FOLIO (First-Order Logic)")
    print("="*80)
    print("  ⚠ Implementation needed - FOLIO dataset download pending")
    print("  Skipping for now...")


def prepare_reclor():
    """Prepare ReClor - Reading comprehension with logic"""
    print("\n" + "="*80)
    print("Benchmark: ReClor (Reading Comprehension + Logic)")
    print("="*80)
    print("  ⚠ Implementation needed - ReClor dataset download pending")
    print("  Skipping for now...")


# ============================================================================
# Main Execution
# ============================================================================

def main():
    """Prepare all datasets"""

    # Create directories
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("\nPreparing Training Benchmarks (20% train / 80% test):")
    print("-" * 80)

    # Already downloaded
    prepare_gsm8k()
    prepare_math()
    prepare_arc()

    # Download and prepare
    prepare_prontoqa()
    prepare_ethics()
    prepare_humaneval()
    prepare_apps()

    # TODO: Implement remaining benchmarks
    # prepare_lsat()
    # prepare_folio()
    # prepare_reclor()

    print("\n" + "="*80)
    print("DATASET PREPARATION SUMMARY")
    print("="*80)

    # Count prepared datasets
    prepared = []
    for benchmark_dir in PROCESSED_DIR.iterdir():
        if benchmark_dir.is_dir():
            train_file = benchmark_dir / "train.txt"
            test_file = benchmark_dir / "test.txt"

            if train_file.exists() and test_file.exists():
                # Count problems
                with open(train_file, 'r') as f:
                    train_count = f.read().count(END_MARKER)
                with open(test_file, 'r') as f:
                    test_count = f.read().count(END_MARKER)

                prepared.append({
                    'name': benchmark_dir.name,
                    'train': train_count,
                    'test': test_count,
                    'total': train_count + test_count
                })

    if prepared:
        print("\nPrepared Benchmarks:")
        print(f"{'Benchmark':<20} {'Train':<10} {'Test':<10} {'Total':<10}")
        print("-" * 50)

        total_train = 0
        total_test = 0

        for p in sorted(prepared, key=lambda x: x['name']):
            print(f"{p['name']:<20} {p['train']:<10} {p['test']:<10} {p['total']:<10}")
            total_train += p['train']
            total_test += p['test']

        print("-" * 50)
        print(f"{'TOTAL':<20} {total_train:<10} {total_test:<10} {total_train + total_test:<10}")

        print(f"\n✓ Prepared {len(prepared)} benchmarks")
        print(f"✓ Total training examples: {total_train}")
        print(f"✓ Total testing examples: {total_test}")
        print(f"✓ Native formats preserved")
    else:
        print("  ⚠ No benchmarks prepared successfully")

    print("\n" + "="*80)
    print("Next step: Implement mixed dataloader for training")
    print("="*80)


if __name__ == "__main__":
    main()
