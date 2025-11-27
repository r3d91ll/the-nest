"""
Prepare Open Assistant (OASST) Dataset for BDH Training

OASST:
- Open Assistant conversation dataset
- Human-generated assistant conversations
- Multi-turn dialogues with quality ratings
- ~160K messages in conversation trees
- From: OpenAssistant/oasst1 on HuggingFace

Output:
- training-datasets/oasst/train.txt
- training-datasets/oasst/validation.txt
"""

import sys
from pathlib import Path
from collections import defaultdict

try:
    from datasets import load_dataset
except ImportError:
    print("Error: datasets library not installed")
    print("Install with: pip install datasets")
    sys.exit(1)

# Paths
DATASETS_DIR = Path("training-datasets/oasst")
TRAIN_FILE = DATASETS_DIR / "train.txt"
VAL_FILE = DATASETS_DIR / "validation.txt"


def build_conversation_trees(dataset):
    """Build conversation trees from flat message list"""
    # Index messages by ID
    messages_by_id = {msg['message_id']: msg for msg in dataset}

    # Group by conversation tree
    trees = defaultdict(list)
    for msg in dataset:
        trees[msg['message_tree_id']].append(msg)

    return trees


def format_conversation(messages):
    """Format a conversation thread"""
    # Sort by created date or use parent relationships
    lines = []
    lines.append("### Conversation")
    lines.append("")

    for msg in messages:
        role = msg['role'].upper()
        text = msg['text']
        lines.append(f"[{role}]")
        lines.append(text)
        lines.append("")

    return '\n'.join(lines)


def main():
    print("=" * 80)
    print("Open Assistant (OASST) Dataset Preparation")
    print("=" * 80)
    print("\nDownloading from HuggingFace: OpenAssistant/oasst1")
    print("This may take a few minutes...")

    # Load dataset
    try:
        dataset = load_dataset("OpenAssistant/oasst1")
        print(f"  ✓ Downloaded successfully")
    except Exception as e:
        print(f"  ✗ Error downloading: {e}")
        sys.exit(1)

    # Create output directory
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)

    # Process splits
    splits = [
        ('train', TRAIN_FILE),
        ('validation', VAL_FILE),
    ]

    stats = {}
    for split_name, output_file in splits:
        print(f"\nProcessing {split_name} split...")

        # Build conversation trees
        trees = build_conversation_trees(dataset[split_name])

        # Format conversations
        conversations = []
        for tree_id, messages in trees.items():
            # Sort messages within tree (by parent relationship ideally)
            sorted_msgs = sorted(messages, key=lambda x: x.get('created_date', ''))
            conv_text = format_conversation(sorted_msgs)
            conversations.append(conv_text)

        content = '\n' + '=' * 60 + '\n\n'.join(conversations)

        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(content)

        size_mb = output_file.stat().st_size / (1024 * 1024)
        stats[split_name] = {
            'conversations': len(trees),
            'messages': len(dataset[split_name]),
            'size_mb': size_mb
        }
        print(f"  ✓ Wrote {len(trees):,} conversations ({len(dataset[split_name]):,} messages)")

    # Statistics
    print("\n" + "=" * 80)
    print("Dataset Summary")
    print("=" * 80)
    total_size = 0
    for split_name, info in stats.items():
        print(f"\n{split_name.capitalize()}:")
        print(f"  Conversations: {info['conversations']:,}")
        print(f"  Total messages: {info['messages']:,}")
        print(f"  Size: {info['size_mb']:.1f} MB")
        total_size += info['size_mb']
    print(f"\nTotal: {total_size:.1f} MB")

    # Language distribution
    print("\n" + "=" * 80)
    print("Language Distribution (train)")
    print("=" * 80)
    lang_counts = defaultdict(int)
    for msg in dataset['train']:
        lang_counts[msg.get('lang', 'unknown')] += 1
    for lang, count in sorted(lang_counts.items(), key=lambda x: -x[1])[:10]:
        print(f"  {lang}: {count:,}")

    # Sample
    print("\n" + "=" * 80)
    print("Sample Message")
    print("=" * 80)
    sample = dataset['train'][0]
    print(f"Role: {sample['role']}")
    print(f"Language: {sample.get('lang', 'unknown')}")
    print(f"Text: {sample['text'][:500]}...")

    print("\n" + "=" * 80)
    print("Preparation Complete!")
    print("=" * 80)


if __name__ == '__main__':
    main()
