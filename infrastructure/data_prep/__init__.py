"""
Data Preparation Utilities

Standalone scripts for preparing training datasets:

Download Scripts (fetch from remote sources):
- prepare_shakespeare.py: Tiny Shakespeare (~1.1MB text)
- prepare_gsm8k_dataset.py: GSM8K math word problems (8.5K problems)
- prepare_arc_dataset.py: ARC benchmark dataset (requires git clone)
- prepare_math_dataset.py: MATH competition problems (requires HuggingFace)

Generator Scripts (create locally):
- generate_arithmetic_simple.py: Simple arithmetic expressions
- generate_math_undergrad.py: Undergraduate math problems

Usage:
    # Download Shakespeare (simplest - just run it)
    python infrastructure/data_prep/prepare_shakespeare.py

    # Download GSM8K
    python infrastructure/data_prep/prepare_gsm8k_dataset.py

    # Generate arithmetic dataset
    python infrastructure/data_prep/generate_arithmetic_simple.py

All datasets are saved to: training-datasets/<dataset_name>/
"""
