#!/usr/bin/env python3
"""
Process OS Commands Dataset

Processes Linux/macOS and Unix command datasets for Levels 1-3.

Input: /home/todd/olympus/models/BDH/training-datasets/os_commands/
Output: /home/todd/olympus/models/BDH/training-datasets/os_commands/processed/

Distribution:
- Level 1: Basic commands (ls, cd, pwd, cat, etc.)
- Level 2: Intermediate commands (grep, find, chmod, pipes)
- Level 3: Advanced commands (awk, sed, scripting)

Created: 2025-11-02
"""

import json
import random
import csv
from pathlib import Path
from typing import List, Dict

# Paths
BDH_ROOT = Path(__file__).parent.parent
OS_COMMANDS_DIR = BDH_ROOT / "training-datasets" / "os_commands"
OUTPUT_DIR = OS_COMMANDS_DIR / "processed"


def load_kaggle_commands() -> List[Dict]:
    """
    Load Linux/macOS commands from Kaggle dataset.

    Expected format: CSV with columns for command, description, examples

    Returns:
        List of command dictionaries
    """
    commands = []
    kaggle_dir = OS_COMMANDS_DIR / "linux_macos"

    if not kaggle_dir.exists():
        print(f"WARNING: {kaggle_dir} not found")
        print("Download first:")
        print("  cd training-datasets/os_commands")
        print("  kaggle datasets download -d vaibhavdlights/linuxcmdmacos-commands")
        print("  unzip linuxcmdmacos-commands.zip -d linux_macos/")
        return []

    # Find CSV files
    csv_files = list(kaggle_dir.glob("*.csv"))

    for csv_file in csv_files:
        try:
            with open(csv_file, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    commands.append({
                        'command': row.get('command', row.get('Command', '')),
                        'description': row.get('description', row.get('Description', '')),
                        'example': row.get('example', row.get('Example', '')),
                        'source': 'kaggle'
                    })
        except Exception as e:
            print(f"Warning: Error reading {csv_file}: {e}")

    return commands


def load_huggingface_commands() -> List[Dict]:
    """
    Load Unix commands from HuggingFace dataset.

    Returns:
        List of command dictionaries
    """
    commands = []
    hf_dir = OS_COMMANDS_DIR / "unix"

    if not hf_dir.exists():
        print(f"WARNING: {hf_dir} not found")
        print("Download first:")
        print("  cd training-datasets/os_commands")
        print("  python -c \"from datasets import load_dataset; ds = load_dataset('harpomaxx/unix-commands'); ds.save_to_disk('unix/')\"")
        return []

    # Load from HuggingFace datasets format
    try:
        import datasets
        dataset = datasets.load_from_disk(str(hf_dir))

        for item in dataset['train']:  # Assuming 'train' split
            commands.append({
                'command': item.get('command', ''),
                'description': item.get('description', ''),
                'example': item.get('example', ''),
                'source': 'huggingface'
            })
    except Exception as e:
        print(f"Warning: Error loading HuggingFace dataset: {e}")
        print("Make sure 'datasets' library is installed: pip install datasets")

    return commands


def categorize_commands_by_complexity(commands: List[Dict]) -> Dict[int, List[Dict]]:
    """
    Categorize commands by complexity level (1-3).

    Level 1: Basic navigation and file operations
    Level 2: Intermediate (searching, permissions, pipes)
    Level 3: Advanced (text processing, scripting)

    Args:
        commands: List of command dictionaries

    Returns:
        Dictionary mapping level -> list of commands
    """
    # Define command categories
    basic_commands = {'ls', 'cd', 'pwd', 'mkdir', 'rmdir', 'cp', 'mv', 'rm', 'cat', 'echo', 'touch', 'clear', 'man', 'help'}
    intermediate_commands = {'grep', 'find', 'chmod', 'chown', 'ln', 'head', 'tail', 'wc', 'sort', 'uniq', 'diff', 'tar', 'gzip', 'ps', 'kill', 'top'}
    advanced_commands = {'awk', 'sed', 'cut', 'paste', 'tr', 'xargs', 'cron', 'bash', 'sh', 'source', 'export', 'alias', 'curl', 'wget', 'ssh', 'scp'}

    categorized = {1: [], 2: [], 3: []}

    for cmd in commands:
        cmd_name = cmd['command'].split()[0].lower() if cmd['command'] else ''

        if cmd_name in basic_commands:
            level = 1
        elif cmd_name in intermediate_commands:
            level = 2
        elif cmd_name in advanced_commands:
            level = 3
        else:
            # Default assignment based on complexity heuristics
            if len(cmd.get('description', '')) < 50:
                level = 1
            elif '|' in cmd.get('example', '') or '>' in cmd.get('example', ''):
                level = 2
            else:
                level = 3

        categorized[level].append(cmd)

    return categorized


def format_command_for_training(cmd: Dict, level: int) -> Dict:
    """
    Format command for training.

    Args:
        cmd: Command dictionary
        level: Curriculum level (1-3)

    Returns:
        Formatted command dictionary
    """
    text_parts = []

    # Command name
    text_parts.append(f"COMMAND: {cmd['command']}")

    # Description
    if cmd.get('description'):
        text_parts.append(f"DESCRIPTION: {cmd['description']}")

    # Example
    if cmd.get('example'):
        text_parts.append(f"EXAMPLE: {cmd['example']}")

    return {
        'level': level,
        'type': 'os_command',
        'command': cmd['command'],
        'text': '\n'.join(text_parts),
        'source': cmd.get('source', 'unknown')
    }


def create_train_val_split(commands: List[Dict], val_ratio: float = 0.2):
    """Split commands into train and validation sets."""
    random.shuffle(commands)
    split_idx = int(len(commands) * (1 - val_ratio))
    return commands[:split_idx], commands[split_idx:]


def save_dataset(commands: List[Dict], output_file: Path):
    """Save dataset to JSONL format."""
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, 'w') as f:
        for cmd in commands:
            f.write(json.dumps(cmd) + '\n')

    print(f"✓ Saved {len(commands)} commands to {output_file}")


def main():
    """Process OS commands dataset."""
    print("=" * 60)
    print("Processing OS Commands Dataset")
    print("=" * 60)

    # Load commands from both sources
    print("\n1. Loading commands from Kaggle (Linux/macOS)...")
    kaggle_commands = load_kaggle_commands()
    print(f"   Loaded {len(kaggle_commands)} commands from Kaggle")

    print("\n2. Loading commands from HuggingFace (Unix)...")
    hf_commands = load_huggingface_commands()
    print(f"   Loaded {len(hf_commands)} commands from HuggingFace")

    # Combine
    all_commands = kaggle_commands + hf_commands
    print(f"\n3. Total commands: {len(all_commands)}")

    if not all_commands:
        print("\nERROR: No commands loaded. Please download datasets first.")
        return

    # Categorize by complexity
    print("\n4. Categorizing commands by complexity (Levels 1-3)...")
    categorized = categorize_commands_by_complexity(all_commands)

    for level, commands in categorized.items():
        print(f"   Level {level}: {len(commands)} commands")

    # Format and save
    print("\n5. Formatting and saving...")

    all_train = []
    all_val = []
    level_info = {}

    for level in [1, 2, 3]:
        commands = categorized[level]

        # Format
        formatted = [format_command_for_training(cmd, level) for cmd in commands]

        # Split
        train_cmds, val_cmds = create_train_val_split(formatted, val_ratio=0.2)

        # Save level-specific files
        save_dataset(train_cmds, OUTPUT_DIR / f"level{level}_train.jsonl")
        save_dataset(val_cmds, OUTPUT_DIR / f"level{level}_val.jsonl")

        # Accumulate
        all_train.extend(train_cmds)
        all_val.extend(val_cmds)

        level_info[str(level)] = {
            'total': len(formatted),
            'train': len(train_cmds),
            'val': len(val_cmds)
        }

    # Save combined files
    print("\n6. Saving combined datasets...")
    save_dataset(all_train, OUTPUT_DIR / "train.jsonl")
    save_dataset(all_val, OUTPUT_DIR / "val.jsonl")

    # Create dataset info
    info = {
        'dataset': 'os_commands',
        'description': 'Linux/macOS and Unix commands for Levels 1-3',
        'total_commands': len(all_commands),
        'train_commands': len(all_train),
        'val_commands': len(all_val),
        'levels': level_info,
        'split_ratio': 0.8,
        'sources': ['kaggle:linuxcmdmacos-commands', 'huggingface:harpomaxx/unix-commands'],
        'processed': '2025-11-02'
    }

    with open(OUTPUT_DIR / "dataset_info.json", 'w') as f:
        json.dump(info, f, indent=2)

    print(f"\n✓ Dataset info saved to {OUTPUT_DIR / 'dataset_info.json'}")

    print("\n" + "=" * 60)
    print("✓ OS Commands Processing Complete!")
    print(f"Output directory: {OUTPUT_DIR}")
    print("=" * 60)

    # Show examples
    if all_train:
        print("\nExample commands:")
        for level in [1, 2, 3]:
            level_cmds = [c for c in all_train if c['level'] == level]
            if level_cmds:
                print(f"\nLevel {level}:")
                print(f"  {level_cmds[0]['text'][:150]}...")


if __name__ == "__main__":
    random.seed(42)
    main()
