#!/usr/bin/env python3
"""
Generate L4 OS Operations Dataset

Creates CS fundamentals and OS operations that build on L3 math primitives:
- File operations (uses boolean logic from L3)
- OS commands (uses variables from L3)
- Basic coding concepts (uses functions, conditionals from L3)
- Control flow (uses comparisons from L3)

Output: training-datasets/os_operations.jsonl
"""

import json
import random
from pathlib import Path
from typing import List, Dict

# File names and extensions
FILES = ['document', 'report', 'data', 'config', 'log', 'output', 'input', 'test']
EXTENSIONS = ['.txt', '.csv', '.json', '.log', '.py', '.md']


def generate_file_operations() -> List[Dict]:
    """Generate file operation examples"""
    examples = []

    for _ in range(150):
        filename = random.choice(FILES) + random.choice(EXTENSIONS)

        # File existence (boolean)
        exists = random.choice([True, False])
        examples.append({
            "input": f"Does file '{filename}' exist? {exists}. Can we read it?",
            "output": "yes" if exists else "no",
            "level": 4,
            "level_name": "High School",
            "task": "file_exists"
        })

        # File permissions (boolean logic)
        read_perm = random.choice([True, False])
        write_perm = random.choice([True, False])

        examples.append({
            "input": f"File has read={read_perm}, write={write_perm}. Can we modify?",
            "output": "yes" if write_perm else "no",
            "level": 4,
            "level_name": "High School",
            "task": "file_permissions"
        })

    return examples


def generate_os_commands() -> List[Dict]:
    """Generate OS command examples (uses variables from L3)"""
    examples = []

    # ls command
    for _ in range(100):
        num_files = random.randint(1, 20)
        examples.append({
            "input": f"Run 'ls'. Found {num_files} files. How many files?",
            "output": str(num_files),
            "level": 4,
            "level_name": "High School",
            "task": "os_ls"
        })

    # grep command (uses conditionals)
    for _ in range(100):
        pattern = random.choice(['error', 'warning', 'info', 'debug'])
        matches = random.randint(0, 50)

        examples.append({
            "input": f"grep '{pattern}' file.log found {matches} matches. How many?",
            "output": str(matches),
            "level": 4,
            "level_name": "High School",
            "task": "os_grep"
        })

    # wc command (word count)
    for _ in range(100):
        lines = random.randint(1, 1000)
        examples.append({
            "input": f"wc -l file.txt shows {lines}. How many lines?",
            "output": str(lines),
            "level": 4,
            "level_name": "High School",
            "task": "os_wc"
        })

    return examples


def generate_coding_basics() -> List[Dict]:
    """Generate basic coding concepts (uses L3 functions and conditionals)"""
    examples = []

    # Variable assignment in code
    for _ in range(150):
        var_name = random.choice(['count', 'total', 'sum', 'result', 'value', 'index'])
        value = random.randint(0, 100)

        examples.append({
            "input": f"Code: {var_name} = {value}. What is {var_name}?",
            "output": str(value),
            "level": 4,
            "level_name": "High School",
            "task": "code_variable"
        })

    # If-else statements (uses L3 conditionals)
    for _ in range(150):
        x = random.randint(1, 20)
        threshold = random.randint(5, 15)

        if x > threshold:
            result = "greater"
        else:
            result = "not_greater"

        examples.append({
            "input": f"if {x} > {threshold}: return 'greater' else: return 'not_greater'. What?",
            "output": result,
            "level": 4,
            "level_name": "High School",
            "task": "code_if_else"
        })

    # For loops (uses L3 functions)
    for _ in range(150):
        n = random.randint(1, 10)
        # Sum from 1 to n
        total = sum(range(1, n + 1))

        examples.append({
            "input": f"for i in range(1, {n+1}): sum += i. What is sum?",
            "output": str(total),
            "level": 4,
            "level_name": "High School",
            "task": "code_for_loop"
        })

    # While loops
    for _ in range(100):
        start = random.randint(1, 5)
        condition = random.randint(10, 20)

        count = 0
        val = start
        while val < condition:
            val += 1
            count += 1

        examples.append({
            "input": f"x = {start}; count = 0; while x < {condition}: x += 1; count += 1. What is count?",
            "output": str(count),
            "level": 4,
            "level_name": "High School",
            "task": "code_while_loop"
        })

    return examples


def generate_control_flow() -> List[Dict]:
    """Generate control flow examples"""
    examples = []

    # Break statements
    for _ in range(100):
        limit = random.randint(5, 15)
        break_at = random.randint(1, limit - 1)

        examples.append({
            "input": f"for i in range({limit}): if i == {break_at}: break. What is i at break?",
            "output": str(break_at),
            "level": 4,
            "level_name": "High School",
            "task": "code_break"
        })

    # Continue statements
    for _ in range(100):
        limit = random.randint(5, 15)
        # Count iterations that don't skip
        count = limit

        examples.append({
            "input": f"for i in range({limit}): if False: continue; count. How many iterations?",
            "output": str(count),
            "level": 4,
            "level_name": "High School",
            "task": "code_continue"
        })

    return examples


def generate_data_structures() -> List[Dict]:
    """Generate basic data structure examples"""
    examples = []

    # Lists
    for _ in range(150):
        list_size = random.randint(1, 20)
        index = random.randint(0, list_size - 1)

        examples.append({
            "input": f"List has {list_size} elements. Valid indices: 0 to ?",
            "output": str(list_size - 1),
            "level": 4,
            "level_name": "High School",
            "task": "data_list_index"
        })

    # List operations
    for _ in range(150):
        initial_len = random.randint(5, 15)
        append_count = random.randint(1, 5)
        final_len = initial_len + append_count

        examples.append({
            "input": f"List has {initial_len} items. Append {append_count} items. How many total?",
            "output": str(final_len),
            "level": 4,
            "level_name": "High School",
            "task": "data_list_append"
        })

    # Dictionaries
    for _ in range(100):
        key = random.choice(['name', 'age', 'city', 'count', 'status'])
        value = random.choice(['Alice', '25', 'NYC', '100', 'active'])

        examples.append({
            "input": f"Dict: {{'{key}': '{value}'}}. What is dict['{key}']?",
            "output": value,
            "level": 4,
            "level_name": "High School",
            "task": "data_dict_access"
        })

    return examples


def main():
    """Generate OS operations dataset"""
    print("=" * 70)
    print("L4 OS OPERATIONS & CODING BASICS DATASET")
    print("=" * 70)
    print()

    print("📝 Generating examples...")
    all_examples = []

    # File operations
    print("   File operations...")
    file_examples = generate_file_operations()
    all_examples.extend(file_examples)
    print(f"      ✅ {len(file_examples)} examples")

    # OS commands
    print("   OS commands...")
    os_examples = generate_os_commands()
    all_examples.extend(os_examples)
    print(f"      ✅ {len(os_examples)} examples")

    # Coding basics
    print("   Coding basics...")
    code_examples = generate_coding_basics()
    all_examples.extend(code_examples)
    print(f"      ✅ {len(code_examples)} examples")

    # Control flow
    print("   Control flow...")
    control_examples = generate_control_flow()
    all_examples.extend(control_examples)
    print(f"      ✅ {len(control_examples)} examples")

    # Data structures
    print("   Data structures...")
    data_examples = generate_data_structures()
    all_examples.extend(data_examples)
    print(f"      ✅ {len(data_examples)} examples")

    print(f"\n   Total examples: {len(all_examples)}")

    # Shuffle
    random.shuffle(all_examples)

    # Save to JSONL
    output_file = Path(__file__).parent / "os_operations.jsonl"
    print(f"\n💾 Saving to {output_file}...")
    with open(output_file, 'w') as f:
        for example in all_examples:
            f.write(json.dumps(example) + '\n')

    print(f"   ✅ Saved {len(all_examples)} examples")

    # Show sample
    print("\n📊 Sample examples:")
    for i, example in enumerate(random.sample(all_examples, 5)):
        print(f"   {i+1}. Input: {example['input'][:70]}...")
        print(f"      Output: {example['output']}")
        print(f"      Task: {example['task']}")
        print()

    print("=" * 70)
    print("L4 BUILDS ON L3 SKILLS:")
    print("=" * 70)
    print("✅ File operations → Uses boolean logic from L3")
    print("✅ OS commands → Uses variables from L3")
    print("✅ Coding (if/for/while) → Uses functions & conditionals from L3")
    print("✅ Control flow → Uses comparisons from L3")
    print("✅ Data structures → Uses all L3 primitives")
    print("\n→ Model progression:")
    print("  L3: Math primitives (variables, functions, booleans)")
    print("  L4: Apply those primitives to CS concepts")
    print("  L5: Advanced algorithms (next level)")
    print("=" * 70)


if __name__ == "__main__":
    main()
