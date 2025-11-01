"""
Create a substantial synthetic logical reasoning dataset

Generate ~1000 logical reasoning problems covering:
- Syllogisms (All A are B, All B are C → All A are C)
- Conditional reasoning (If P then Q, P → Q)
- Negation (Not all A are B)
- Disjunction (Either A or B)
"""

import random
from pathlib import Path

random.seed(42)

# Templates for different reasoning types
SYLLOG_TEMPLATES = [
    ("All {A} are {B}. All {B} are {C}. Therefore, all {A} are {C}.", "Valid"),
    ("No {A} are {B}. All {C} are {A}. Therefore, no {C} are {B}.", "Valid"),
    ("Some {A} are {B}. All {B} are {C}. Therefore, some {A} are {C}.", "Valid"),
    ("All {A} are {B}. Some {B} are {C}. Therefore, some {A} are {C}.", "Invalid"),
    ("All {A} are {B}. No {B} are {C}. Therefore, no {A} are {C}.", "Valid"),
]

CONDITIONAL_TEMPLATES = [
    ("If {P}, then {Q}. {P}. Therefore, {Q}.", "Valid (Modus Ponens)"),
    ("If {P}, then {Q}. Not {Q}. Therefore, not {P}.", "Valid (Modus Tollens)"),
    ("If {P}, then {Q}. {Q}. Therefore, {P}.", "Invalid (Affirming Consequent)"),
    ("If {P}, then {Q}. Not {P}. Therefore, not {Q}.", "Invalid (Denying Antecedent)"),
]

CATEGORIES = [
    ("cats", "mammals", "animals"),
    ("squares", "rectangles", "shapes"),
    ("roses", "flowers", "plants"),
    ("penguins", "birds", "animals"),
    ("integers", "numbers", "mathematical objects"),
    ("dogs", "pets", "animals"),
    ("oak trees", "trees", "plants"),
    ("students", "learners", "people"),
    ("trucks", "vehicles", "machines"),
    ("novels", "books", "written works"),
]

PREDICATES = [
    ("it rains", "the ground is wet"),
    ("you study hard", "you pass the exam"),
    ("the alarm goes off", "I wake up"),
    ("water freezes", "the temperature is below 0°C"),
    ("the sun shines", "it is daytime"),
    ("you exercise regularly", "you stay healthy"),
    ("plants get sunlight", "they grow"),
    ("you save money", "you can buy things"),
    ("the battery is charged", "the device works"),
    ("you practice daily", "you improve"),
]

def generate_syllogism(idx):
    """Generate a syllogism problem"""
    template, validity = random.choice(SYLLOG_TEMPLATES)
    a, b, c = random.choice(CATEGORIES)

    argument = template.format(A=a, B=b, C=c)

    problem = f"""=== PROBLEM logic_syllogism_{idx} ===

Type: Syllogistic Reasoning

Argument:
{argument}

Question: Is this argument valid?
Answer: {validity}

=== END PROBLEM ===
"""
    return problem


def generate_conditional(idx):
    """Generate a conditional reasoning problem"""
    template, validity = random.choice(CONDITIONAL_TEMPLATES)
    p, q = random.choice(PREDICATES)

    argument = template.format(P=p, Q=q)

    problem = f"""=== PROBLEM logic_conditional_{idx} ===

Type: Conditional Reasoning

Argument:
{argument}

Question: Is this argument valid?
Answer: {validity}

=== END PROBLEM ===
"""
    return problem


def generate_complex(idx):
    """Generate more complex multi-premise arguments"""
    scenarios = [
        {
            'premises': [
                "All scientists are rational thinkers.",
                "All rational thinkers value evidence.",
                "Marie is a scientist."
            ],
            'conclusion': "Marie values evidence.",
            'validity': "Valid"
        },
        {
            'premises': [
                "If a number is even, it is divisible by 2.",
                "12 is divisible by 2.",
                "Therefore, 12 is even."
            ],
            'conclusion': "12 is even.",
            'validity': "Invalid (Affirming the Consequent)"
        },
        {
            'premises': [
                "Either the door is locked or someone is home.",
                "The door is not locked."
            ],
            'conclusion': "Someone is home.",
            'validity': "Valid (Disjunctive Syllogism)"
        },
        {
            'premises': [
                "No vegetables are meats.",
                "All carrots are vegetables."
            ],
            'conclusion': "No carrots are meats.",
            'validity': "Valid"
        },
    ]

    scenario = random.choice(scenarios)
    premises_text = "\n".join([f"Premise {i+1}: {p}" for i, p in enumerate(scenario['premises'])])

    problem = f"""=== PROBLEM logic_complex_{idx} ===

Type: Multi-Premise Argument

{premises_text}

Conclusion: {scenario['conclusion']}

Question: Is this conclusion valid given the premises?
Answer: {scenario['validity']}

=== END PROBLEM ===
"""
    return problem


def main():
    """Generate dataset"""
    print("="*80)
    print("CREATING SYNTHETIC LOGICAL REASONING DATASET")
    print("="*80)

    problems = []

    # Generate 400 syllogisms
    print("Generating syllogistic reasoning problems...")
    for i in range(400):
        problems.append(generate_syllogism(i))

    # Generate 400 conditional reasoning
    print("Generating conditional reasoning problems...")
    for i in range(400):
        problems.append(generate_conditional(i))

    # Generate 200 complex multi-premise
    print("Generating complex arguments...")
    for i in range(200):
        problems.append(generate_complex(i))

    print(f"\nGenerated {len(problems)} logical reasoning problems")

    # Shuffle and split
    random.shuffle(problems)
    split_idx = int(len(problems) * 0.20)
    train = problems[:split_idx]
    test = problems[split_idx:]

    # Save
    output_dir = Path("experiments/reasoning_engine/data/processed/logic_reasoning")
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "train.txt", 'w') as f:
        for p in train:
            f.write(p)

    with open(output_dir / "test.txt", 'w') as f:
        for p in test:
            f.write(p)

    print(f"\n✓ Saved {len(train)} training problems")
    print(f"✓ Saved {len(test)} testing problems")

    print("\n" + "="*80)
    print(f"SYNTHETIC LOGICAL REASONING DATASET COMPLETE")
    print("="*80)
    print(f"Training examples: {len(train)}")
    print("Replaces: ProntoQA (60 examples)")
    print(f"Improvement: {len(train) / 60:.1f}x more data")


if __name__ == "__main__":
    main()
