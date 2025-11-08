#!/usr/bin/env python3
"""
Generate Computer Science content for Phase 3, 4, and 5.

Phase 3 (Middle School - 2,500 iterations):
- Basic bash commands (simplified man pages)
- Bash scripting examples
- Python basics

Phase 4 (High School - 2,500 iterations):
- Full man pages for common commands
- Python algorithms and data structures
- Linux From Scratch basics

Phase 5 (College - 3,334 iterations):
- Advanced algorithms (graph algorithms, dynamic programming)
- Complete LFS sections
- BLFS (Beyond Linux From Scratch)
"""

import subprocess
import sys
from pathlib import Path
from typing import Optional, List
from multiprocessing import Pool, cpu_count
from functools import lru_cache


# ============================================================================
# Man Page Extraction (from manwrapper)
# ============================================================================

@lru_cache(maxsize=1000)
def get_man_page(topic: str) -> str:
    """
    Extract man page for a command using manwrapper approach.

    Cached to avoid repeated subprocess calls for the same command.

    Args:
        topic: Command name (e.g., 'ls', 'grep', 'find')

    Returns:
        Man page content as string
    """
    cmd = ['man', '-P', 'cat', topic]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    stdout, stderr = p.communicate()

    encoding = sys.getdefaultencoding()

    if stdout:
        return stdout.decode(encoding)
    if stderr:
        return "Error: " + stderr.decode(encoding)


def extract_man_page_section(man_text: str, section: str) -> str:
    """
    Extract specific section from man page.

    Args:
        man_text: Full man page text
        section: Section name (e.g., 'SYNOPSIS', 'DESCRIPTION', 'EXAMPLES')

    Returns:
        Section content
    """
    lines = man_text.split('\n')
    in_section = False
    section_lines = []

    for line in lines:
        # Section headers are usually all caps
        if line.strip().upper() == section.upper():
            in_section = True
            section_lines.append(line)
            continue

        # Next section (another all-caps header)
        if in_section and line.strip() and line.strip().isupper() and len(line.strip()) > 2:
            break

        if in_section:
            section_lines.append(line)

    return '\n'.join(section_lines)


def simplify_man_page(man_text: str) -> str:
    """
    Simplify man page to essential sections for Phase 3 (middle school).

    Keeps: NAME, SYNOPSIS, DESCRIPTION (first paragraph), EXAMPLES

    Args:
        man_text: Full man page

    Returns:
        Simplified version (~3-5KB instead of full 10-20KB)
    """
    sections = []

    # Extract key sections
    for section_name in ['NAME', 'SYNOPSIS', 'DESCRIPTION', 'EXAMPLES']:
        section_text = extract_man_page_section(man_text, section_name)
        if section_text:
            sections.append(section_text)

            # For DESCRIPTION, only take first 10 lines (overview)
            if section_name == 'DESCRIPTION':
                lines = section_text.split('\n')
                if len(lines) > 15:
                    sections[-1] = '\n'.join(lines[:15]) + '\n...(truncated for brevity)'

    return '\n\n'.join(sections)


# ============================================================================
# Phase 3: Middle School CS (2,500 iterations)
# ============================================================================

PHASE3_COMMANDS = [
    # File operations (300 iterations)
    'ls', 'cd', 'pwd', 'cat', 'less', 'head', 'tail', 'touch', 'mkdir', 'rm',
    'cp', 'mv', 'file', 'wc', 'stat',

    # Text processing (300 iterations)
    'grep', 'sed', 'awk', 'cut', 'sort', 'uniq', 'tr', 'paste', 'join', 'diff',

    # File search (200 iterations)
    'find', 'locate', 'which', 'whereis', 'type',

    # Permissions (200 iterations)
    'chmod', 'chown', 'chgrp', 'umask', 'su', 'sudo',

    # Process management (200 iterations)
    'ps', 'top', 'kill', 'killall', 'bg', 'fg', 'jobs', 'nice', 'nohup',

    # System info (200 iterations)
    'df', 'du', 'free', 'uname', 'hostname', 'uptime', 'who', 'whoami', 'date',

    # Archiving (200 iterations)
    'tar', 'gzip', 'gunzip', 'zip', 'unzip', 'bzip2',

    # Network (200 iterations)
    'ping', 'ssh', 'scp', 'wget', 'curl', 'netstat', 'ifconfig', 'ip',

    # Text editors (100 iterations)
    'nano', 'vim', 'emacs',
]


def generate_phase3_cs_iteration(iteration_idx: int, commands_list: List[str]) -> str:
    """
    Generate Phase 3 CS iteration (simplified man pages + examples).

    Args:
        iteration_idx: 0-2,499 (within Phase 3 CS domain)
        commands_list: List of commands to cycle through

    Returns:
        Iteration content (~16KB)
    """
    content_parts = []

    # Cycle through commands (multiple per iteration to fill 16KB)
    # Each simplified man page ~3-4KB, so fit 3-4 per iteration
    commands_per_iter = 4
    start_idx = (iteration_idx * commands_per_iter) % len(commands_list)

    for i in range(commands_per_iter):
        cmd_idx = (start_idx + i) % len(commands_list)
        cmd = commands_list[cmd_idx]

        # Get full man page
        man_text = get_man_page(cmd)

        if "Error:" in man_text:
            # Command not available, use placeholder
            content_parts.append(f"=== {cmd.upper()} ===\n\nCommand not available on this system.\n")
        else:
            # Simplify for Phase 3
            simplified = simplify_man_page(man_text)
            content_parts.append(f"=== {cmd.upper()} ===\n\n{simplified}\n")

    # Add bash scripting examples every 10 iterations
    if iteration_idx % 10 == 5:
        content_parts.append(generate_bash_script_example(iteration_idx))

    # Add Python example every 10 iterations
    if iteration_idx % 10 == 8:
        content_parts.append(generate_python_example(iteration_idx // 10))

    return '\n\n'.join(content_parts)


def generate_bash_script_example(seed: int) -> str:
    """Generate simple bash script examples."""
    examples = [
        """=== BASH SCRIPTING EXAMPLE ===

#!/bin/bash
# Simple backup script

source_dir="$1"
backup_dir="$2"

if [ -z "$source_dir" ] || [ -z "$backup_dir" ]; then
    echo "Usage: $0 SOURCE_DIR BACKUP_DIR"
    exit 1
fi

timestamp=$(date +%Y%m%d_%H%M%S)
tar -czf "${backup_dir}/backup_${timestamp}.tar.gz" "$source_dir"
echo "Backup created: backup_${timestamp}.tar.gz"
""",
        """=== BASH SCRIPTING EXAMPLE ===

#!/bin/bash
# Check disk usage and alert

threshold=80
usage=$(df / | tail -1 | awk '{print $5}' | sed 's/%//')

if [ "$usage" -gt "$threshold" ]; then
    echo "WARNING: Disk usage is ${usage}%"
    echo "Clean up files in /tmp or /var/log"
else
    echo "Disk usage is ${usage}% (OK)"
fi
""",
        """=== BASH SCRIPTING EXAMPLE ===

#!/bin/bash
# Process log files

log_dir="/var/log"
output_file="error_summary.txt"

echo "Error Summary - $(date)" > "$output_file"
echo "================================" >> "$output_file"

for log in "$log_dir"/*.log; do
    if [ -f "$log" ]; then
        errors=$(grep -c "ERROR" "$log" 2>/dev/null || echo 0)
        echo "$(basename $log): $errors errors" >> "$output_file"
    fi
done

echo "Summary saved to $output_file"
""",
    ]

    return examples[seed % len(examples)]


def generate_python_example(seed: int) -> str:
    """Generate simple Python examples."""
    examples = [
        """=== PYTHON BASICS EXAMPLE ===

# Variables and data types
name = "Alice"
age = 25
scores = [85, 92, 78, 95]

# Functions
def calculate_average(numbers):
    return sum(numbers) / len(numbers)

# Conditionals
avg = calculate_average(scores)
if avg >= 90:
    grade = "A"
elif avg >= 80:
    grade = "B"
else:
    grade = "C"

print(f"{name} (age {age}) has average {avg:.1f} (grade {grade})")
""",
        """=== PYTHON BASICS EXAMPLE ===

# Lists and loops
fruits = ["apple", "banana", "cherry", "date"]

# For loop
print("Fruits:")
for fruit in fruits:
    print(f"  - {fruit}")

# List comprehension
uppercase = [fruit.upper() for fruit in fruits]
print(f"Uppercase: {uppercase}")

# Dictionary
inventory = {"apples": 10, "bananas": 5, "cherries": 20}
for fruit, count in inventory.items():
    print(f"{fruit}: {count} in stock")
""",
        """=== PYTHON BASICS EXAMPLE ===

# File operations
def count_lines(filename):
    try:
        with open(filename, 'r') as f:
            lines = f.readlines()
            return len(lines)
    except FileNotFoundError:
        return 0

# String manipulation
def reverse_words(text):
    words = text.split()
    return ' '.join(reversed(words))

# Example usage
text = "Hello world from Python"
reversed_text = reverse_words(text)
print(f"Original: {text}")
print(f"Reversed: {reversed_text}")
""",
    ]

    return examples[seed % len(examples)]


# ============================================================================
# Phase 4: High School CS (2,500 iterations)
# ============================================================================

def generate_phase4_cs_iteration(iteration_idx: int) -> str:
    """
    Generate Phase 4 CS iteration (full man pages + algorithms).

    Args:
        iteration_idx: 0-2,499 (within Phase 4 CS domain)

    Returns:
        Iteration content (~16KB)
    """
    # First third: Full man pages (no simplification)
    if iteration_idx < 833:
        cmd = PHASE3_COMMANDS[iteration_idx % len(PHASE3_COMMANDS)]
        man_text = get_man_page(cmd)
        return f"=== FULL MAN PAGE: {cmd.upper()} ===\n\n{man_text}"

    # Second third: Python algorithms
    elif iteration_idx < 1666:
        algo_idx = iteration_idx - 833
        return generate_algorithm_example(algo_idx)

    # Final third: Linux From Scratch excerpts
    else:
        lfs_idx = iteration_idx - 1666
        return generate_lfs_excerpt(lfs_idx)


def generate_algorithm_example(algo_idx: int) -> str:
    """Generate algorithm examples (sorting, searching, data structures)."""
    algorithms = [
        """=== ALGORITHM: Bubble Sort ===

def bubble_sort(arr):
    n = len(arr)
    for i in range(n):
        for j in range(0, n - i - 1):
            if arr[j] > arr[j + 1]:
                arr[j], arr[j + 1] = arr[j + 1], arr[j]
    return arr

# Time complexity: O(n²)
# Space complexity: O(1)
# Best for: Small datasets, nearly sorted data

example = [64, 34, 25, 12, 22, 11, 90]
sorted_arr = bubble_sort(example.copy())
print(f"Original: {example}")
print(f"Sorted: {sorted_arr}")
""",
        """=== ALGORITHM: Binary Search ===

def binary_search(arr, target):
    left, right = 0, len(arr) - 1

    while left <= right:
        mid = (left + right) // 2

        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            left = mid + 1
        else:
            right = mid - 1

    return -1

# Time complexity: O(log n)
# Space complexity: O(1)
# Requires: Sorted array

arr = [1, 3, 5, 7, 9, 11, 13, 15]
target = 7
index = binary_search(arr, target)
print(f"Found {target} at index {index}")
""",
        """=== DATA STRUCTURE: Linked List ===

class Node:
    def __init__(self, data):
        self.data = data
        self.next = None

class LinkedList:
    def __init__(self):
        self.head = None

    def append(self, data):
        new_node = Node(data)
        if not self.head:
            self.head = new_node
            return

        current = self.head
        while current.next:
            current = current.next
        current.next = new_node

    def display(self):
        elements = []
        current = self.head
        while current:
            elements.append(current.data)
            current = current.next
        return elements

# Example usage
ll = LinkedList()
for val in [1, 2, 3, 4, 5]:
    ll.append(val)
print(f"Linked list: {ll.display()}")
""",
    ]

    return algorithms[algo_idx % len(algorithms)]


def generate_lfs_excerpt(lfs_idx: int) -> str:
    """Generate Linux From Scratch concept excerpts."""
    # Placeholder - in real implementation, would load from LFS book
    concepts = [
        """=== LINUX FROM SCRATCH: Toolchain Concepts ===

A toolchain is the set of tools used to build software:
- Compiler (gcc): Translates source code to machine code
- Binutils: Tools for working with binary files (assembler, linker)
- C Library (glibc): Standard library for C programs
- Headers: Interface definitions for system calls

Building from scratch requires a bootstrap process:
1. Build cross-compiler (host → target)
2. Use cross-compiler to build target toolchain
3. Use target toolchain to build rest of system

This ensures the system is self-hosting and not dependent on host.
""",
        """=== LINUX FROM SCRATCH: Package Management Basics ===

When building LFS, you track installed files manually or with tools:

Option 1: Install directly
- Simple but hard to remove/upgrade

Option 2: Package management
- More complex but enables easy removal/upgrade
- Popular: dpkg, RPM, pacman

Option 3: Staged installs (DESTDIR)
- Install to temporary location
- Create package from files
- Install package to real system

Most LFS builders use BLFS package manager or custom scripts.
""",
    ]

    return concepts[lfs_idx % len(concepts)]


# ============================================================================
# Phase 5: College CS (3,334 iterations)
# ============================================================================

def generate_phase5_cs_iteration(iteration_idx: int) -> str:
    """Generate Phase 5 CS iteration (advanced algorithms + complete LFS)."""
    # First third: Advanced algorithms
    if iteration_idx < 1111:
        return generate_advanced_algorithm(iteration_idx)

    # Second third: Complete LFS sections
    elif iteration_idx < 2222:
        return generate_complete_lfs_section(iteration_idx - 1111)

    # Final third: BLFS content
    else:
        return generate_blfs_content(iteration_idx - 2222)


def generate_advanced_algorithm(algo_idx: int) -> str:
    """Generate advanced algorithm examples."""
    # Placeholder for advanced algorithms
    return f"=== ADVANCED ALGORITHM {algo_idx} ===\n\n(To be implemented with graph algorithms, dynamic programming, etc.)"


def generate_complete_lfs_section(section_idx: int) -> str:
    """Generate complete LFS section."""
    # Placeholder - would load actual LFS book content
    return f"=== LFS SECTION {section_idx} ===\n\n(To be implemented with actual LFS book content)"


def generate_blfs_content(blfs_idx: int) -> str:
    """Generate BLFS content."""
    # Placeholder - would load actual BLFS book content
    return f"=== BLFS SECTION {blfs_idx} ===\n\n(To be implemented with actual BLFS book content)"


# ============================================================================
# Main Generation Functions
# ============================================================================

def _generate_single_iteration(args):
    """Helper function for parallel generation."""
    i, phase, output_dir = args

    if phase == 3:
        content = generate_phase3_cs_iteration(i, PHASE3_COMMANDS)
    elif phase == 4:
        content = generate_phase4_cs_iteration(i)
    elif phase == 5:
        content = generate_phase5_cs_iteration(i)
    else:
        raise ValueError(f"Invalid phase: {phase}")

    # Save to file
    filepath = output_dir / f"iteration_{i:05d}.txt"
    filepath.write_text(content, encoding='utf-8')

    return i


def generate_cs_iterations(phase: int, output_dir: Path, num_iterations: int, workers: int = None):
    """
    Generate CS iterations for a phase using multiprocessing.

    Args:
        phase: 3, 4, or 5
        output_dir: Directory to save iterations
        num_iterations: Number of iterations to generate
        workers: Number of worker processes (default: cpu_count())
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    if workers is None:
        workers = cpu_count()

    print(f"Generating Phase {phase} CS iterations...")
    print(f"  Output: {output_dir}/")
    print(f"  Count: {num_iterations}")
    print(f"  Workers: {workers} parallel processes")
    print()

    # Prepare arguments for parallel processing
    args_list = [(i, phase, output_dir) for i in range(num_iterations)]

    # Use multiprocessing pool
    with Pool(processes=workers) as pool:
        completed = 0
        for _ in pool.imap_unordered(_generate_single_iteration, args_list, chunksize=10):
            completed += 1
            if completed % 100 == 0:
                print(f"  Generated {completed} / {num_iterations} iterations...")

    print(f"\n✓ Phase {phase} CS generation complete")


def main():
    """Generate CS content for all phases."""
    base_dir = Path(__file__).parent

    # Phase 3: 2,500 iterations
    generate_cs_iterations(
        phase=3,
        output_dir=base_dir / "phase3_cs",
        num_iterations=2500
    )

    # Phase 4: 2,500 iterations
    generate_cs_iterations(
        phase=4,
        output_dir=base_dir / "phase4_cs",
        num_iterations=2500
    )

    # Phase 5: 3,334 iterations
    generate_cs_iterations(
        phase=5,
        output_dir=base_dir / "phase5_cs",
        num_iterations=3334
    )


if __name__ == "__main__":
    main()
