#!/usr/bin/env python3
"""
Download validation benchmarks for evaluating fine-tuned models.

These are CLEAN validation sets that were NOT used in training or fine-tuning.
We use them to test true generalization, not memorization.
"""

import os
from pathlib import Path
from datasets import load_dataset

# Base directory for processed data
DATA_DIR = Path(__file__).parent.parent / "data" / "processed"


def download_hellaswag():
    """
    HellaSwag: Common sense reasoning benchmark
    Task: Complete sentences with the most plausible continuation
    """
    print("Downloading HellaSwag...")
    dataset = load_dataset("Rowan/hellaswag", split="validation")

    output_dir = DATA_DIR / "hellaswag"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Format: Context + endings, label indicates correct ending
    with open(output_dir / "test.txt", "w") as f:
        for i, item in enumerate(dataset):
            f.write(f"=== Problem {i+1} ===\n")
            f.write(f"Context: {item['ctx']}\n")
            f.write(f"Question: {item['activity_label']}\n")
            for j, ending in enumerate(item['endings']):
                f.write(f"({chr(65+j)}) {ending}\n")
            correct_answer = chr(65 + int(item['label']))
            f.write(f"Answer: ({correct_answer})\n")
            f.write("=== End ===\n\n")

    print(f"✓ HellaSwag: {len(dataset)} validation examples")


def download_mmlu():
    """
    MMLU: Massive Multitask Language Understanding
    57 subjects from STEM, humanities, social sciences
    """
    print("Downloading MMLU...")

    # Download all subjects
    dataset = load_dataset("cais/mmlu", "all", split="test")

    output_dir = DATA_DIR / "mmlu"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Format as multiple choice questions
    with open(output_dir / "test.txt", "w") as f:
        for i, item in enumerate(dataset):
            f.write(f"=== Problem {i+1} ===\n")
            f.write(f"Subject: {item['subject']}\n")
            f.write(f"Question: {item['question']}\n")
            for j, choice in enumerate(item['choices']):
                f.write(f"({chr(65+j)}) {choice}\n")
            f.write(f"Answer: ({chr(65 + item['answer'])})\n")
            f.write("=== End ===\n\n")

    print(f"✓ MMLU: {len(dataset)} test examples")


def download_winogrande():
    """
    WinoGrande: Pronoun resolution and common sense reasoning
    Task: Fill in the blank with correct pronoun
    """
    print("Downloading WinoGrande...")
    dataset = load_dataset("winogrande", "winogrande_xl", split="validation")

    output_dir = DATA_DIR / "winogrande"
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "test.txt", "w") as f:
        for i, item in enumerate(dataset):
            f.write(f"=== Problem {i+1} ===\n")
            f.write(f"Sentence: {item['sentence']}\n")
            f.write(f"(A) {item['option1']}\n")
            f.write(f"(B) {item['option2']}\n")
            correct_answer = 'A' if item['answer'] == '1' else 'B'
            f.write(f"Answer: ({correct_answer})\n")
            f.write("=== End ===\n\n")

    print(f"✓ WinoGrande: {len(dataset)} validation examples")


def download_mathqa():
    """
    MathQA: Math word problems with rationales
    Alternative to MATH benchmark for testing generalization
    """
    print("Downloading MathQA...")
    dataset = load_dataset("math_qa", split="test")

    output_dir = DATA_DIR / "mathqa"
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "test.txt", "w") as f:
        for i, item in enumerate(dataset):
            f.write(f"=== Problem {i+1} ===\n")
            f.write(f"Problem: {item['Problem']}\n")
            f.write(f"Rationale: {item['Rationale']}\n")
            f.write(f"Options: {item['options']}\n")
            f.write(f"Answer: {item['correct']}\n")
            f.write("=== End ===\n\n")

    print(f"✓ MathQA: {len(dataset)} test examples")


def main():
    print("=" * 60)
    print("Downloading Validation Benchmarks")
    print("=" * 60)
    print("\nThese benchmarks are CLEAN - never used in training/fine-tuning")
    print("They test true generalization, not memorization.\n")

    benchmarks = [
        ("HellaSwag", download_hellaswag, "Common sense reasoning"),
        ("MMLU", download_mmlu, "57 subjects, general knowledge"),
        ("WinoGrande", download_winogrande, "Pronoun resolution"),
        ("MathQA", download_mathqa, "Math word problems"),
    ]

    for name, func, description in benchmarks:
        print(f"\n{name}: {description}")
        print("-" * 60)
        try:
            func()
        except Exception as e:
            print(f"✗ Error downloading {name}: {e}")
            continue

    print("\n" + "=" * 60)
    print("Download Complete!")
    print("=" * 60)
    print("\nValidation benchmarks ready at:")
    print(f"  {DATA_DIR}/hellaswag/test.txt")
    print(f"  {DATA_DIR}/mmlu/test.txt")
    print(f"  {DATA_DIR}/winogrande/test.txt")
    print(f"  {DATA_DIR}/mathqa/test.txt")
    print("\nThese are in ADDITION to existing clean benchmarks:")
    print(f"  {DATA_DIR}/humaneval/test.txt")
    print(f"  {DATA_DIR}/prontoqa/test.txt")


if __name__ == "__main__":
    main()
