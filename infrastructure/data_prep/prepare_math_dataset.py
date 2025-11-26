"""
Prepare MATH Dataset for BDH Training

MATH (Mathematics Aptitude Test of Heuristics):
- 12,500 competition mathematics problems
- 7 subjects: Algebra, Counting & Probability, Geometry, Intermediate Algebra,
  Number Theory, Prealgebra, Precalculus
- 5 difficulty levels (1-5)
- Tests mathematical reasoning across full spectrum from high school to competition math

Serialization Strategy:
1. Download from HuggingFace
2. Convert JSON to text format
3. Include problem + solution for training
4. Preserve level and type metadata for analysis
5. Target size: ~5-10MB (comparable to GSM8K)

Output:
- training-datasets/MATH/train.txt
- training-datasets/MATH/test.txt
- training-datasets/MATH/metadata.json (for level/subject analysis)
"""

import json
from pathlib import Path
from datasets import load_dataset

# Paths
DATASETS_DIR = Path("training-datasets/MATH")
DATASETS_DIR.mkdir(parents=True, exist_ok=True)

print("="*80)
print("Downloading MATH Dataset from HuggingFace")
print("="*80)

# Load dataset from HuggingFace - all 7 subjects
print("\nLoading dataset from all subjects...")
subjects = ['algebra', 'counting_and_probability', 'geometry', 'intermediate_algebra',
            'number_theory', 'prealgebra', 'precalculus']

all_problems = []

for subject in subjects:
    print(f"  Loading {subject}...", end="")
    try:
        subject_data = load_dataset("EleutherAI/hendrycks_math", subject)
        # Combine train and test splits
        all_problems.extend(subject_data['train'])
        all_problems.extend(subject_data['test'])
        print(f" ✓ {len(subject_data['train']) + len(subject_data['test'])} problems")
    except Exception as e:
        print(f" ✗ Error: {e}")

print(f"\n✓ Total loaded: {len(all_problems)} problems")

# Shuffle and create 20/80 split (2,500 train / 10,000 test)
import random
random.seed(1337)
random.shuffle(all_problems)

split_idx = int(0.2 * len(all_problems))
all_train = all_problems[:split_idx]
all_test = all_problems[split_idx:]

print(f"✓ Split: {len(all_train)} training, {len(all_test)} test (20/80)")

# Serialize to text format
def serialize_problems(problems, split="train"):
    """Convert problems to text format"""
    text_lines = []
    metadata = []

    for idx, problem in enumerate(problems):
        # Format: Problem + Solution with clear boundaries
        problem_text = problem['problem']
        solution_text = problem['solution']
        level = problem['level']
        problem_type = problem['type']

        # Create formatted text
        formatted = f"=== Problem {idx+1} ===\n"
        formatted += f"Level: {level} | Type: {problem_type}\n"
        formatted += f"\n{problem_text}\n"
        formatted += f"\n--- Solution ---\n"
        formatted += f"{solution_text}\n"
        formatted += "=== End ===\n\n"

        text_lines.append(formatted)

        # Store metadata
        metadata.append({
            'idx': idx,
            'level': level,
            'type': problem_type,
            'split': split,
            'problem_length': len(problem_text),
            'solution_length': len(solution_text),
        })

    return '\n'.join(text_lines), metadata

print("\n" + "="*80)
print("Serializing Training Set")
print("="*80)

train_text, train_metadata = serialize_problems(all_train, split="train")
print(f"✓ Serialized {len(train_metadata)} training problems")
print(f"✓ Size: {len(train_text):,} chars ({len(train_text.encode('utf-8'))/1024/1024:.2f} MB)")

print("\n" + "="*80)
print("Serializing Test Set")
print("="*80)

test_text, test_metadata = serialize_problems(all_test, split="test")
print(f"✓ Serialized {len(test_metadata)} test problems")
print(f"✓ Size: {len(test_text):,} chars ({len(test_text.encode('utf-8'))/1024/1024:.2f} MB)")

# Write files
print("\n" + "="*80)
print("Writing Files")
print("="*80)

train_file = DATASETS_DIR / "train.txt"
test_file = DATASETS_DIR / "test.txt"
metadata_file = DATASETS_DIR / "metadata.json"

with open(train_file, 'w') as f:
    f.write(train_text)
print(f"✓ Wrote {train_file}")

with open(test_file, 'w') as f:
    f.write(test_text)
print(f"✓ Wrote {test_file}")

# Save metadata
metadata = {
    'train': train_metadata,
    'test': test_metadata,
    'subjects': list(set(m['type'] for m in train_metadata)),
    'levels': list(set(m['level'] for m in train_metadata)),
}

with open(metadata_file, 'w') as f:
    json.dump(metadata, f, indent=2)
print(f"✓ Wrote {metadata_file}")

# Statistics
print("\n" + "="*80)
print("Dataset Statistics")
print("="*80)

from collections import Counter

train_types = Counter(m['type'] for m in train_metadata)
train_levels = Counter(m['level'] for m in train_metadata)

print("\nSubjects in training set:")
for subject, count in sorted(train_types.items()):
    print(f"  {subject}: {count} ({count/len(train_metadata)*100:.1f}%)")

print("\nDifficulty levels in training set:")
for level in sorted(train_levels.keys()):
    count = train_levels[level]
    print(f"  Level {level}: {count} ({count/len(train_metadata)*100:.1f}%)")

print("\n" + "="*80)
print("Dataset Preparation Complete!")
print("="*80)
print(f"\nFiles created:")
print(f"  {train_file} ({len(train_text.encode('utf-8'))/1024/1024:.2f} MB)")
print(f"  {test_file} ({len(test_text.encode('utf-8'))/1024/1024:.2f} MB)")
print(f"  {metadata_file}")
print(f"\nNext steps:")
print(f"  1. Train BDH on MATH:")
print(f"     python experiments/math_competition/code/train_math.py")
print(f"  2. Analyze by difficulty level:")
print(f"     python experiments/math_competition/code/analyze_by_level.py")
print(f"  3. Analyze by subject:")
print(f"     python experiments/math_competition/code/analyze_by_subject.py")
