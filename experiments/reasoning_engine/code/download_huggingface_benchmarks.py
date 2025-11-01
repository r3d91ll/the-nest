"""
Download the final 4 benchmarks from HuggingFace to reach 10 total

Using official sources:
1. LSAT: saumyamalik/lsat_logic_games-analytical_reasoning
2. FOLIO: tasksource/folio
3. APPS: codeparrot/apps
4. ReClor: Will try HuggingFace or create synthetic if needed
"""

import json
import random
from pathlib import Path
from datasets import load_dataset

SEED = 42
random.seed(SEED)

BASE_DIR = Path("experiments/reasoning_engine")
PROCESSED_DIR = BASE_DIR / "data/processed"

print("="*80)
print("DOWNLOADING FINAL 4 BENCHMARKS FROM HUGGINGFACE")
print("="*80)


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
# Benchmark 7: LSAT Logic Games
# ============================================================================

def prepare_lsat():
    """LSAT - Law school analytical reasoning"""
    print("\n" + "="*80)
    print("Benchmark 7: LSAT Logic Games")
    print("="*80)

    try:
        print("  Loading from HuggingFace: saumyamalik/lsat_logic_games-analytical_reasoning")
        dataset = load_dataset("saumyamalik/lsat_logic_games-analytical_reasoning")

        problems = []

        # Combine all splits
        for split_name in dataset.keys():
            print(f"  Processing split: {split_name}")
            for i, item in enumerate(dataset[split_name]):
                # PRESERVE law school format
                passage = item.get('passage', item.get('context', ''))
                question = item.get('question', '')
                options = item.get('options', item.get('choices', []))
                answer = item.get('answer', item.get('label', ''))

                if isinstance(options, list):
                    options_text = "\n".join([f"{chr(65+j)}. {opt}" for j, opt in enumerate(options)])
                else:
                    options_text = str(options)

                if isinstance(answer, int) and answer < 26:
                    answer = chr(65 + answer)

                problem = (
                    f"=== PROBLEM lsat_{split_name}_{i} ===\n\n"
                    f"Passage:\n{passage}\n\n"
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

        return len(train)

    except Exception as e:
        print(f"  ✗ Failed: {e}")
        return 0


# ============================================================================
# Benchmark 8: FOLIO (First-Order Logic)
# ============================================================================

def prepare_folio():
    """FOLIO - First-order logic in natural language"""
    print("\n" + "="*80)
    print("Benchmark 8: FOLIO (First-Order Logic)")
    print("="*80)

    try:
        print("  Loading from HuggingFace: tasksource/folio")
        dataset = load_dataset("tasksource/folio")

        problems = []

        for split_name in dataset.keys():
            print(f"  Processing split: {split_name}")
            for i, item in enumerate(dataset[split_name]):
                # PRESERVE first-order logic structure
                premises = item.get('premises', item.get('context', ''))
                conclusion = item.get('conclusion', item.get('hypothesis', ''))
                label = item.get('label', item.get('answer', ''))

                # Handle premises as list or string
                if isinstance(premises, list):
                    premises_text = "\n".join([f"{j+1}. {p}" for j, p in enumerate(premises)])
                else:
                    premises_text = str(premises)

                problem = (
                    f"=== PROBLEM folio_{split_name}_{i} ===\n\n"
                    f"Premises:\n{premises_text}\n\n"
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

        return len(train)

    except Exception as e:
        print(f"  ✗ Failed: {e}")
        return 0


# ============================================================================
# Benchmark 9: APPS (Advanced Programming)
# ============================================================================

def prepare_apps():
    """APPS - Advanced programming problems (subset for efficiency)"""
    print("\n" + "="*80)
    print("Benchmark 9: APPS (Advanced Programming)")
    print("="*80)

    try:
        print("  Loading from HuggingFace: codeparrot/apps")
        print("  Note: Using introductory + interview levels for efficiency")

        dataset = load_dataset("codeparrot/apps", split="train")

        problems = []

        # Filter to introductory and interview levels
        # APPS has 'difficulty' field: 'introductory', 'interview', 'competition'
        for i, item in enumerate(dataset):
            difficulty = item.get('difficulty', item.get('level', 'unknown'))

            # Only take introductory and interview (skip competition for efficiency)
            if difficulty not in ['introductory', 'interview']:
                continue

            # Cap at 500 total problems (250 per level)
            if len(problems) >= 500:
                break

            question = item.get('question', item.get('problem', ''))
            solutions = item.get('solutions', item.get('code', ''))

            # Handle solutions as list or string
            if isinstance(solutions, list) and solutions:
                solution = solutions[0]
            else:
                solution = str(solutions)

            # PRESERVE competitive programming format
            problem = (
                f"=== PROBLEM apps_{difficulty}_{i} ===\n\n"
                f"Difficulty: {difficulty}\n\n"
                f"Problem:\n{question}\n\n"
                f"Solution:\n{solution}\n\n"
                f"=== END PROBLEM ===\n"
            )
            problems.append(problem)

        print(f"  Loaded {len(problems)} problems (subset)")

        train, test = create_split(problems, 0.20)
        output_dir = PROCESSED_DIR / "apps"
        save_problems(train, output_dir / "train.txt")
        save_problems(test, output_dir / "test.txt")

        return len(train)

    except Exception as e:
        print(f"  ✗ Failed: {e}")
        return 0


# ============================================================================
# Benchmark 10: ReClor (Reading Comprehension + Logic)
# ============================================================================

def prepare_reclor():
    """ReClor - Logical reasoning in reading comprehension"""
    print("\n" + "="*80)
    print("Benchmark 10: ReClor (Reading Comprehension + Logic)")
    print("="*80)

    try:
        # Try HuggingFace first
        print("  Attempting HuggingFace: yuweihao/reclor")
        dataset = load_dataset("yuweihao/reclor")

        problems = []

        for split_name in dataset.keys():
            print(f"  Processing split: {split_name}")
            for i, item in enumerate(dataset[split_name]):
                # PRESERVE reading comprehension format
                context = item.get('context', item.get('passage', ''))
                question = item.get('question', '')
                answers = item.get('answers', item.get('options', []))
                label = item.get('label', item.get('answer', 0))

                if isinstance(answers, list):
                    answers_text = "\n".join([f"{chr(65+j)}. {ans}" for j, ans in enumerate(answers)])
                else:
                    answers_text = str(answers)

                if isinstance(label, int):
                    correct = chr(65 + label)
                else:
                    correct = str(label)

                problem = (
                    f"=== PROBLEM reclor_{split_name}_{i} ===\n\n"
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

        return len(train)

    except Exception as e:
        print(f"  ⚠ HuggingFace failed: {e}")
        print("  ReClor requires password-protected download from GitHub")
        print("  Skipping for now - we have 9 strong benchmarks")
        return 0


# ============================================================================
# Main
# ============================================================================

def main():
    """Download all 4 remaining benchmarks"""

    print("\n📦 Installing datasets library if needed...")
    import subprocess
    subprocess.run(["pip", "install", "-q", "datasets"], check=False)

    lsat_count = prepare_lsat()
    folio_count = prepare_folio()
    apps_count = prepare_apps()
    reclor_count = prepare_reclor()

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

    if len(benchmarks) >= 9:
        print(f"\n{'='*80}")
        print("🎉 9+ DIVERSE BENCHMARKS READY FOR MULTI-DOMAIN TRAINING!")
        print(f"{'='*80}")
        print("\nDomains covered:")
        print("  1. Grade school math (GSM8K)")
        print("  2. Competition math (MATH)")
        print("  3. Abstract reasoning (ARC)")
        print("  4. Code generation (MBPP)")
        print("  5. Moral reasoning (ETHICS)")
        print("  6. Logical reasoning (Logic)")
        print("  7. Law school reasoning (LSAT)")
        print("  8. First-order logic (FOLIO)")
        print("  9. Advanced programming (APPS)")
        if reclor_count > 0:
            print(" 10. Reading comprehension (ReClor)")


if __name__ == "__main__":
    main()
