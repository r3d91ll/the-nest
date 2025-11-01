"""
Download the remaining 4 benchmarks to reach 10 total

Need to add:
7. LSAT - Law school logical reasoning
8. FOLIO - First-order logic in natural language
9. ReClor - Reading comprehension requiring logic
10. APPS - Advanced programming problems
"""

import json
import random
import requests
import tarfile
import zipfile
from pathlib import Path
from tqdm import tqdm

SEED = 42
random.seed(SEED)

BASE_DIR = Path("experiments/reasoning_engine")
RAW_DIR = BASE_DIR / "data/raw"
PROCESSED_DIR = BASE_DIR / "data/processed"

print("="*80)
print("DOWNLOADING REMAINING 4 BENCHMARKS (7-10)")
print("="*80)


def download_file(url: str, dest: Path):
    """Download with progress bar"""
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists():
        print(f"  ✓ Already exists: {dest.name}")
        return

    print(f"  Downloading: {url}")
    response = requests.get(url, stream=True)
    response.raise_for_status()

    total = int(response.headers.get('content-length', 0))
    with open(dest, 'wb') as f, tqdm(desc=dest.name, total=total, unit='iB', unit_scale=True) as pbar:
        for chunk in response.iter_content(chunk_size=8192):
            size = f.write(chunk)
            pbar.update(size)


def create_split(problems: list, train_fraction: float = 0.20):
    """20/80 split"""
    shuffled = problems.copy()
    random.shuffle(shuffled)
    split_idx = int(len(shuffled) * train_fraction)
    return shuffled[:split_idx], shuffled[split_idx:]


def save_problems(problems: list, output_path: Path):
    """Save to file"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        for problem in problems:
            f.write(problem)
            if not problem.endswith('\n'):
                f.write('\n')
    print(f"  ✓ Saved {len(problems)} problems to {output_path.name}")


# ============================================================================
# Benchmark 7: LSAT (Law School Reasoning)
# ============================================================================

def prepare_lsat():
    """LSAT - Law school analytical reasoning"""
    print("\n" + "="*80)
    print("Benchmark 7: LSAT (Law School Reasoning)")
    print("="*80)

    # LSAT dataset from AR-LSAT paper
    url = "https://raw.githubusercontent.com/zhongwanjun/AR-LSAT/main/data/AR-LSAT.json"
    download_path = RAW_DIR / "lsat" / "data.json"

    try:
        download_file(url, download_path)

        problems = []
        with open(download_path, 'r') as f:
            data = json.load(f)

            for i, item in enumerate(data):
                # PRESERVE law school format - context + question + options
                context = item.get('context', '')
                question = item.get('question', '')
                options = item.get('options', [])
                answer = item.get('answer', '')

                options_text = "\n".join([f"{chr(65+j)}. {opt}" for j, opt in enumerate(options)])

                problem = (
                    f"=== PROBLEM lsat_{i} ===\n\n"
                    f"Context:\n{context}\n\n"
                    f"Question: {question}\n\n"
                    f"Options:\n{options_text}\n\n"
                    f"Answer: {answer}\n\n"
                    f"=== END PROBLEM ===\n"
                )
                problems.append(problem)

        print(f"  Loaded {len(problems)} problems")

        train, test = create_split(problems, 0.20)
        output_dir = PROCESSED_DIR / "lsat"
        save_problems(train, output_dir / "train.txt")
        save_problems(test, output_dir / "test.txt")

    except Exception as e:
        print(f"  ✗ Failed: {e}")


# ============================================================================
# Benchmark 8: FOLIO (First-Order Logic)
# ============================================================================

def prepare_folio():
    """FOLIO - First-order logic in natural language"""
    print("\n" + "="*80)
    print("Benchmark 8: FOLIO (First-Order Logic)")
    print("="*80)

    # FOLIO from Yale-LILY
    url = "https://raw.githubusercontent.com/Yale-LILY/FOLIO/main/data/folio-train.jsonl"
    download_path = RAW_DIR / "folio" / "train.jsonl"

    try:
        download_file(url, download_path)

        problems = []
        with open(download_path, 'r') as f:
            for i, line in enumerate(f):
                data = json.loads(line)

                # PRESERVE first-order logic structure
                premises = data.get('premises', '')
                conclusion = data.get('conclusion', '')
                label = data.get('label', '')

                problem = (
                    f"=== PROBLEM folio_{i} ===\n\n"
                    f"Premises:\n{premises}\n\n"
                    f"Conclusion: {conclusion}\n\n"
                    f"Valid: {label}\n\n"
                    f"=== END PROBLEM ===\n"
                )
                problems.append(problem)

        print(f"  Loaded {len(problems)} problems")

        train, test = create_split(problems, 0.20)
        output_dir = PROCESSED_DIR / "folio"
        save_problems(train, output_dir / "train.txt")
        save_problems(test, output_dir / "test.txt")

    except Exception as e:
        print(f"  ✗ Failed: {e}")


# ============================================================================
# Benchmark 9: ReClor (Reading Comprehension + Logic)
# ============================================================================

def prepare_reclor():
    """ReClor - Logical reasoning in reading comprehension"""
    print("\n" + "="*80)
    print("Benchmark 9: ReClor (Reading Comprehension + Logic)")
    print("="*80)

    # ReClor dataset
    url = "https://raw.githubusercontent.com/yuweihao/reclor/main/data/train.json"
    download_path = RAW_DIR / "reclor" / "train.json"

    try:
        download_file(url, download_path)

        problems = []
        with open(download_path, 'r') as f:
            data = json.load(f)

            for i, item in enumerate(data):
                # PRESERVE reading comprehension format
                context = item.get('context', '')
                question = item.get('question', '')
                answers = item.get('answers', [])
                label = item.get('label', 0)

                answers_text = "\n".join([f"{chr(65+j)}. {ans}" for j, ans in enumerate(answers)])
                correct = chr(65 + label)

                problem = (
                    f"=== PROBLEM reclor_{i} ===\n\n"
                    f"Passage:\n{context}\n\n"
                    f"Question: {question}\n\n"
                    f"Choices:\n{answers_text}\n\n"
                    f"Answer: {correct}\n\n"
                    f"=== END PROBLEM ===\n"
                )
                problems.append(problem)

        print(f"  Loaded {len(problems)} problems")

        train, test = create_split(problems, 0.20)
        output_dir = PROCESSED_DIR / "reclor"
        save_problems(train, output_dir / "train.txt")
        save_problems(test, output_dir / "test.txt")

    except Exception as e:
        print(f"  ✗ Failed: {e}")


# ============================================================================
# Benchmark 10: APPS (Advanced Programming)
# ============================================================================

def prepare_apps():
    """APPS - Advanced programming problems (subset for efficiency)"""
    print("\n" + "="*80)
    print("Benchmark 10: APPS (Advanced Programming)")
    print("="*80)

    print("  Note: APPS is very large (~1.5GB)")
    print("  Using representative subset from introductory + interview levels")

    url = "https://people.eecs.berkeley.edu/~hendrycks/APPS.tar.gz"
    download_path = RAW_DIR / "apps" / "APPS.tar.gz"

    try:
        download_file(url, download_path)

        # Extract
        extract_dir = RAW_DIR / "apps"
        if not (extract_dir / "APPS").exists():
            print("  Extracting (this may take a few minutes)...")
            with tarfile.open(download_path, 'r:gz') as tar:
                tar.extractall(extract_dir)

        # Process introductory and interview levels only
        problems = []
        levels = ["introductory", "interview"]

        for level in levels:
            level_dir = extract_dir / "APPS" / "train" / level

            if not level_dir.exists():
                continue

            print(f"  Processing {level} level...")

            # Each problem in its own directory
            problem_dirs = sorted(level_dir.iterdir())[:250]  # Cap at 250 per level

            for problem_dir in problem_dirs:
                if not problem_dir.is_dir():
                    continue

                try:
                    question_file = problem_dir / "question.txt"
                    solutions_file = problem_dir / "solutions.json"

                    if not (question_file.exists() and solutions_file.exists()):
                        continue

                    with open(question_file, 'r') as f:
                        question = f.read()

                    with open(solutions_file, 'r') as f:
                        solutions = json.load(f)

                    if solutions:
                        # PRESERVE competitive programming format
                        problem = (
                            f"=== PROBLEM apps_{level}_{problem_dir.name} ===\n\n"
                            f"Problem:\n{question}\n\n"
                            f"Solution:\n{solutions[0]}\n\n"
                            f"=== END PROBLEM ===\n"
                        )
                        problems.append(problem)

                except Exception:
                    continue

        print(f"  Loaded {len(problems)} problems (subset)")

        train, test = create_split(problems, 0.20)
        output_dir = PROCESSED_DIR / "apps"
        save_problems(train, output_dir / "train.txt")
        save_problems(test, output_dir / "test.txt")

    except Exception as e:
        print(f"  ✗ Failed: {e}")


# ============================================================================
# Main
# ============================================================================

def main():
    """Download all 4 remaining benchmarks"""

    prepare_lsat()
    prepare_folio()
    prepare_reclor()
    prepare_apps()

    print("\n" + "="*80)
    print("FINAL SUMMARY - ALL 10 BENCHMARKS")
    print("="*80)

    # Count all benchmarks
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
    print(f"✓ Total training examples: {total_train:,}")
    print(f"✓ Total testing examples: {total_test:,}")

    if len(benchmarks) >= 10:
        print(f"\n{'='*80}")
        print("🎉 ALL 10 BENCHMARKS READY FOR MULTI-DOMAIN TRAINING!")
        print(f"{'='*80}")


if __name__ == "__main__":
    main()
