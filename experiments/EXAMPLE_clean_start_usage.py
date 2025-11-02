#!/usr/bin/env python3
"""
Example: Using the experiment_utils clean-start pattern

This demonstrates how to use the reusable clean-start utility
instead of duplicating the code in every training script.
"""

import argparse
from pathlib import Path

# Import the utility (assumes it's in the same directory or pythonpath)
from experiment_utils import add_clean_start_argument, handle_clean_start


def main():
    # ========================================
    # BEFORE: Old way (duplicated in each script)
    # ========================================
    # parser = argparse.ArgumentParser(description='Train model')
    # parser.add_argument('--clean-start', action='store_true',
    #                     help='Delete all checkpoints, metrics, and figures before starting')
    # args = parser.parse_args()
    #
    # # ... lots of manual cleanup code ...
    # if args.clean_start:
    #     print("🗑️  CLEAN START - Removing old artifacts")
    #     for artifact in OUTPUT_DIR.glob("*.pt"):
    #         artifact.unlink()
    #     for artifact in OUTPUT_DIR.glob("*.jsonl"):
    #         artifact.unlink()
    #     # ... etc ...

    # ========================================
    # AFTER: New way (using utility)
    # ========================================

    # 1. Create parser and add the clean-start argument
    parser = argparse.ArgumentParser(description='Train model')
    add_clean_start_argument(parser)  # ← Single line adds the argument
    args = parser.parse_args()

    # 2. Setup output directory
    OUTPUT_DIR = Path("runs/my_experiment")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 3. Handle clean-start in one line
    handle_clean_start(OUTPUT_DIR, args.clean_start)  # ← Does everything!

    # That's it! The utility:
    # - Removes checkpoints (*.pt, *.pth, *.ckpt)
    # - Removes metrics (*.jsonl)
    # - Removes configs (*.json)
    # - Removes figures/ directory
    # - Prints nice formatted output
    # - Warns if checkpoints exist but not cleaning

    print("Training would start here...")


if __name__ == "__main__":
    main()


# ========================================
# ADVANCED USAGE
# ========================================

def advanced_example():
    """
    Advanced usage with custom file patterns and directories.
    """
    from experiment_utils import clean_experiment_artifacts

    parser = argparse.ArgumentParser()
    add_clean_start_argument(parser)
    args = parser.parse_args()

    OUTPUT_DIR = Path("runs/my_experiment")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.clean_start:
        # Custom patterns and directories to clean
        clean_experiment_artifacts(
            OUTPUT_DIR,
            patterns=['*.pt', '*.pth', '*.log', '*.txt'],  # Custom file patterns
            subdirs=['figures', 'plots', '__pycache__'],   # Custom directories
            verbose=True  # Print what's being removed
        )


# ========================================
# MIGRATION GUIDE
# ========================================
"""
To migrate an existing training script:

1. Add import:
   from experiment_utils import add_clean_start_argument, handle_clean_start

2. Replace manual argparse setup:
   OLD:
       parser.add_argument('--clean-start', action='store_true', help='...')
   NEW:
       add_clean_start_argument(parser)

3. Replace manual cleanup code:
   OLD:
       if args.clean_start:
           for artifact in OUTPUT_DIR.glob("*.pt"):
               artifact.unlink()
           # ... many more lines ...
   NEW:
       handle_clean_start(OUTPUT_DIR, args.clean_start)

That's it! You've reduced 30+ lines of code to 2 lines.
"""
