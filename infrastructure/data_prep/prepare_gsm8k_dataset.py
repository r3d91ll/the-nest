"""
Prepare GSM8K Dataset for BDH Training

GSM8K (Grade School Math 8K):
- 8,500 grade school math word problems
- Each has: question + chain-of-thought solution + numerical answer
- Tests multi-step mathematical reasoning

Serialization Strategy:
1. Convert JSON to readable text format with clear boundaries
2. Maintain problem boundaries (for layer analysis)
3. Include chain-of-thought reasoning steps
4. Target size: ~2-3MB (comparable to Shakespeare/ARC)

Output:
- training-datasets/gsm8k/train.txt
- training-datasets/gsm8k/val.txt
- training-datasets/gsm8k/problem_boundaries.json (for analysis)
"""

import json
import requests
from pathlib import Path

# Paths
DATASETS_DIR = Path("training-datasets/gsm8k")
DATASETS_DIR.mkdir(parents=True, exist_ok=True)

def download_gsm8k():
    """Download GSM8K dataset from official source"""

    print("="*80)
    print("GSM8K Dataset Preparation")
    print("="*80)

    # GSM8K is available via Hugging Face datasets or direct download
    # Using direct download from OpenAI's dataset repository

    base_url = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data"

    datasets = {
        'train': f"{base_url}/train.jsonl",
        'test': f"{base_url}/test.jsonl",
    }

    data = {}

    for split, url in datasets.items():
        print(f"\nDownloading {split} set from {url}...")
        try:
            response = requests.get(url)
            response.raise_for_status()

            # Parse JSONL (one JSON object per line)
            problems = []
            for line in response.text.strip().split('\n'):
                if line.strip():
                    problems.append(json.loads(line))

            data[split] = problems
            print(f"  ✓ Downloaded {len(problems)} problems")

        except Exception as e:
            print(f"  ✗ Error downloading {split}: {e}")
            print(f"\nAlternative: Install via pip and use datasets library:")
            print(f"  pip install datasets")
            print(f"  from datasets import load_dataset")
            print(f"  gsm8k = load_dataset('gsm8k', 'main')")
            return None

    return data

def serialize_problem(problem, problem_id):
    """
    Convert single GSM8K problem to text format

    Problem structure:
    {
        "question": "Natalia sold clips to 48 of her friends...",
        "answer": "Natalia sold 48/2 = <<48/2=24>>24 clips..."
    }
    """
    lines = []

    # Problem header
    lines.append(f"=== PROBLEM {problem_id} ===")
    lines.append("")

    # Question
    lines.append("Question:")
    lines.append(problem['question'])
    lines.append("")

    # Answer (includes reasoning steps)
    lines.append("Solution:")

    # Parse answer to extract reasoning steps
    answer_text = problem['answer']

    # GSM8K answers have format: "step1. step2. #### final_answer"
    # Split by the final answer marker
    if '####' in answer_text:
        reasoning, final_answer = answer_text.split('####')
        lines.append(reasoning.strip())
        lines.append("")
        lines.append(f"Final Answer: {final_answer.strip()}")
    else:
        lines.append(answer_text)

    lines.append("")
    lines.append("=== END PROBLEM ===")
    lines.append("")

    return '\n'.join(lines)

def create_training_file(problems, output_path, boundaries_path, split_name):
    """
    Create training file from GSM8K problems

    Saves:
    - Text file for BDH training
    - JSON file with problem boundary positions (for analysis)
    """
    print(f"\nCreating {split_name} file: {output_path}")

    text_parts = []
    boundaries = []
    current_pos = 0

    for idx, problem in enumerate(problems):
        problem_id = f"{split_name}_{idx:05d}"
        problem_text = serialize_problem(problem, problem_id)
        text_parts.append(problem_text)

        # Record boundary
        boundaries.append({
            'problem_id': problem_id,
            'start_byte': current_pos,
            'end_byte': current_pos + len(problem_text.encode('utf-8')),
            'start_char': len(''.join(text_parts[:-1])),
            'end_char': len(''.join(text_parts)),
            'question': problem['question'][:100] + '...' if len(problem['question']) > 100 else problem['question'],
        })

        current_pos += len(problem_text.encode('utf-8'))

    # Write training file
    full_text = ''.join(text_parts)
    with open(output_path, 'w') as f:
        f.write(full_text)

    print(f"  ✓ Wrote {len(full_text)} characters ({len(full_text.encode('utf-8'))} bytes)")
    print(f"  ✓ {len(boundaries)} problem boundaries")

    # Write boundaries
    with open(boundaries_path, 'w') as f:
        json.dump(boundaries, f, indent=2)

    print(f"  ✓ Boundaries saved to {boundaries_path}")

    return full_text, boundaries

def main():
    # Download dataset
    data = download_gsm8k()

    if data is None:
        print("\n✗ Failed to download GSM8K dataset")
        print("Please download manually or use datasets library")
        return

    # Create training file
    train_file = DATASETS_DIR / "train.txt"
    train_boundaries = DATASETS_DIR / "train_boundaries.json"

    train_text, train_bounds = create_training_file(
        data['train'],
        train_file,
        train_boundaries,
        'train'
    )

    # Create test file (use as validation)
    test_file = DATASETS_DIR / "test.txt"
    test_boundaries = DATASETS_DIR / "test_boundaries.json"

    test_text, test_bounds = create_training_file(
        data['test'],
        test_file,
        test_boundaries,
        'test'
    )

    # Summary
    print("\n" + "="*80)
    print("Dataset Summary")
    print("="*80)
    print(f"\nTraining:")
    print(f"  Problems: {len(data['train'])}")
    print(f"  Size: {len(train_text.encode('utf-8')) / 1024:.1f} KB")
    print(f"  File: {train_file}")

    print(f"\nTest (Validation):")
    print(f"  Problems: {len(data['test'])}")
    print(f"  Size: {len(test_text.encode('utf-8')) / 1024:.1f} KB")
    print(f"  File: {test_file}")

    # Show sample
    print("\n" + "="*80)
    print("Sample Problem")
    print("="*80)
    sample_text = serialize_problem(data['train'][0], 'sample_000')
    print(sample_text[:500] + "..." if len(sample_text) > 500 else sample_text)

    print("\n" + "="*80)
    print("Preparation Complete!")
    print("="*80)
    print("\nNext Steps:")
    print("  1. Train BDH on GSM8K:")
    print("     python train_gsm8k.py")
    print("\n  2. Analyze layer patterns:")
    print("     python analyze_gsm8k_layers.py")
    print("\n  3. Compare to Shakespeare/ARC:")
    print("     python compare_all_datasets.py")
    print("\nPrediction: Layer 3-4 dominance (intermediate complexity)")

if __name__ == '__main__':
    main()
