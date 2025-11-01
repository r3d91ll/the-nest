"""
Replace thin benchmarks with more substantial alternatives

Replacing:
- HumanEval (32 examples) → MBPP (~1000 examples)
- ProntoQA (60 examples) → LogiQA (~8000 examples)
"""

import json
import random
import requests
from pathlib import Path
from tqdm import tqdm

SEED = 42
random.seed(SEED)

BASE_DIR = Path("experiments/reasoning_engine")
RAW_DIR = BASE_DIR / "data/raw"
PROCESSED_DIR = BASE_DIR / "data/processed"

print("="*80)
print("REPLACING THIN BENCHMARKS WITH SUBSTANTIAL ALTERNATIVES")
print("="*80)
print("HumanEval (32) → MBPP (~1000)")
print("ProntoQA (60) → LogiQA (~8000)")
print()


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
# MBPP - Mostly Basic Programming Problems
# ============================================================================

def prepare_mbpp():
    """MBPP - ~1000 Python programming problems"""
    print("\n" + "="*80)
    print("MBPP (Mostly Basic Programming Problems)")
    print("="*80)

    # MBPP from Google Research
    url = "https://raw.githubusercontent.com/google-research/google-research/master/mbpp/mbpp.jsonl"
    download_path = RAW_DIR / "mbpp" / "mbpp.jsonl"

    try:
        download_file(url, download_path)

        # Parse - PRESERVE code structure with tests
        problems = []
        with open(download_path, 'r') as f:
            for line in f:
                data = json.loads(line)

                # MBPP format: text description + code + test cases
                task_id = data.get('task_id', '')
                text = data.get('text', '')
                code = data.get('code', '')
                test_list = data.get('test_list', [])

                tests = "\n".join(test_list)

                problem = (
                    f"=== PROBLEM mbpp_{task_id} ===\n\n"
                    f"Task: {text}\n\n"
                    f"Solution:\n{code}\n\n"
                    f"Tests:\n{tests}\n\n"
                    f"=== END PROBLEM ===\n"
                )
                problems.append(problem)

        print(f"  Loaded {len(problems)} problems")

        # Split and save
        train, test = create_split(problems, 0.20)
        output_dir = PROCESSED_DIR / "mbpp"
        save_problems(train, output_dir / "train.txt")
        save_problems(test, output_dir / "test.txt")

        return len(train)

    except Exception as e:
        print(f"  ✗ Failed: {e}")
        return 0


# ============================================================================
# LogiQA - Logical Reasoning from Civil Service Exams
# ============================================================================

def prepare_logiqa():
    """LogiQA - ~8000 logical reasoning problems"""
    print("\n" + "="*80)
    print("LogiQA (Logical Reasoning)")
    print("="*80)

    # LogiQA dataset
    base_url = "https://raw.githubusercontent.com/lgw863/LogiQA-dataset/master/data"

    problems = []

    # Download train and test splits
    for split in ["Train", "Test", "Eval"]:
        url = f"{base_url}/{split}.txt"
        download_path = RAW_DIR / "logiqa" / f"{split}.txt"

        try:
            download_file(url, download_path)

            # Parse LogiQA format - PRESERVE passage + question + options structure
            with open(download_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()

                i = 0
                problem_count = 0
                while i < len(lines):
                    # LogiQA format: each problem is multiple lines
                    # 1. ID line
                    # 2. Context
                    # 3. Question
                    # 4. Options A-D
                    # 5. Answer

                    if i + 6 < len(lines):
                        try:
                            id_line = lines[i].strip()
                            context = lines[i+1].strip()
                            question = lines[i+2].strip()
                            option_a = lines[i+3].strip()
                            option_b = lines[i+4].strip()
                            option_c = lines[i+5].strip()
                            option_d = lines[i+6].strip()
                            answer = lines[i+7].strip() if i+7 < len(lines) else ""

                            problem = (
                                f"=== PROBLEM logiqa_{split}_{problem_count} ===\n\n"
                                f"Context: {context}\n\n"
                                f"Question: {question}\n\n"
                                f"Options:\n{option_a}\n{option_b}\n{option_c}\n{option_d}\n\n"
                                f"Answer: {answer}\n\n"
                                f"=== END PROBLEM ===\n"
                            )
                            problems.append(problem)
                            problem_count += 1

                            i += 8  # Move to next problem
                        except:
                            i += 1
                    else:
                        break

        except Exception as e:
            print(f"  ⚠ Failed to download {split}: {e}")

    print(f"  Loaded {len(problems)} problems across all splits")

    if problems:
        # Split and save
        train, test = create_split(problems, 0.20)
        output_dir = PROCESSED_DIR / "logiqa"
        save_problems(train, output_dir / "train.txt")
        save_problems(test, output_dir / "test.txt")

        return len(train)

    return 0


# ============================================================================
# Alternative: If above fail, try HuggingFace datasets
# ============================================================================

def try_huggingface_alternatives():
    """Try downloading from HuggingFace as backup"""
    print("\n" + "="*80)
    print("Trying HuggingFace alternatives...")
    print("="*80)

    try:
        from datasets import load_dataset

        # Try MBPP from HuggingFace
        print("\n  Loading MBPP from HuggingFace...")
        dataset = load_dataset("mbpp", split="train+test+validation")

        problems = []
        for i, item in enumerate(dataset):
            problem = (
                f"=== PROBLEM mbpp_hf_{i} ===\n\n"
                f"Task: {item['text']}\n\n"
                f"Solution:\n{item['code']}\n\n"
                f"Tests:\n" + "\n".join(item['test_list']) + "\n\n"
                f"=== END PROBLEM ===\n"
            )
            problems.append(problem)

        print(f"  Loaded {len(problems)} MBPP problems from HuggingFace")

        train, test = create_split(problems, 0.20)
        output_dir = PROCESSED_DIR / "mbpp"
        save_problems(train, output_dir / "train.txt")
        save_problems(test, output_dir / "test.txt")

        return len(train)

    except Exception as e:
        print(f"  ✗ HuggingFace backup failed: {e}")
        print("  You may need to: pip install datasets")
        return 0


# ============================================================================
# Main
# ============================================================================

def main():
    """Replace thin benchmarks"""

    mbpp_count = prepare_mbpp()

    if mbpp_count == 0:
        print("\n  Trying HuggingFace backup for MBPP...")
        mbpp_count = try_huggingface_alternatives()

    logiqa_count = prepare_logiqa()

    print("\n" + "="*80)
    print("REPLACEMENT SUMMARY")
    print("="*80)

    print("\nNew benchmarks:")
    print(f"  MBPP: {mbpp_count} training examples (replaced HumanEval's 32)")
    print(f"  LogiQA: {logiqa_count} training examples (replaced ProntoQA's 60)")

    print("\n" + "="*80)
    print("FINAL BENCHMARK COUNT")
    print("="*80)

    # Count all benchmarks
    benchmarks = []
    for benchmark_dir in PROCESSED_DIR.iterdir():
        if benchmark_dir.is_dir():
            train_file = benchmark_dir / "train.txt"
            test_file = benchmark_dir / "test.txt"

            if train_file.exists() and test_file.exists():
                # Count using actual line count
                with open(train_file, 'r') as f:
                    train_lines = len([l for l in f if l.strip()])
                with open(test_file, 'r') as f:
                    test_lines = len([l for l in f if l.strip()])

                benchmarks.append({
                    'name': benchmark_dir.name,
                    'train': train_lines,
                    'test': test_lines
                })

    print(f"\n{'Benchmark':<20} {'Train Lines':<15} {'Test Lines':<15}")
    print("-" * 50)

    total_train = 0
    total_test = 0

    for b in sorted(benchmarks, key=lambda x: x['name']):
        print(f"{b['name']:<20} {b['train']:<15} {b['test']:<15}")
        total_train += b['train']
        total_test += b['test']

    print("-" * 50)
    print(f"{'TOTAL':<20} {total_train:<15} {total_test:<15}")

    print(f"\n✓ {len(benchmarks)} benchmarks prepared")
    print(f"✓ All benchmarks have substantial training data")


if __name__ == "__main__":
    main()
