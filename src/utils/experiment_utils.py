#!/usr/bin/env python3
"""
Reusable utilities for BDH experiments

Provides common patterns like clean-start, argument parsing, README generation, etc.
"""

import argparse
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


def add_clean_start_argument(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """
    Add --clean-start argument to an argument parser.

    Args:
        parser: ArgumentParser instance to add the argument to

    Returns:
        The modified parser (for chaining)

    Example:
        parser = argparse.ArgumentParser(description='Train model')
        add_clean_start_argument(parser)
        args = parser.parse_args()
    """
    parser.add_argument(
        '--clean-start',
        action='store_true',
        help='Delete all checkpoints, metrics, and artifacts before starting (fresh restart)'
    )
    return parser


def clean_experiment_artifacts(
    output_dir: Path,
    patterns: Optional[List[str]] = None,
    subdirs: Optional[List[str]] = None,
    verbose: bool = True
) -> int:
    """
    Clean training artifacts from an experiment directory.

    Args:
        output_dir: Directory to clean artifacts from
        patterns: List of glob patterns for files to remove (default: checkpoints, metrics, configs)
        subdirs: List of subdirectory names to remove (default: figures)
        verbose: Print removal messages

    Returns:
        Number of items removed

    Example:
        output_dir = Path("runs/experiment_name")
        num_removed = clean_experiment_artifacts(output_dir)
    """
    if patterns is None:
        patterns = ['*.pt', '*.pth', '*.ckpt', '*.jsonl', '*.json']

    if subdirs is None:
        subdirs = ['figures', '__pycache__']

    removed_count = 0

    if verbose:
        print(f"\n{'='*80}")
        print("🗑️  CLEAN START - Removing old artifacts")
        print(f"{'='*80}")

    # Remove files matching patterns
    for pattern in patterns:
        for artifact in output_dir.glob(pattern):
            try:
                artifact.unlink()
                if verbose:
                    artifact_type = _get_artifact_type(pattern)
                    print(f"  ✓ Removed {artifact_type}: {artifact.name}")
                removed_count += 1
            except Exception as e:
                if verbose:
                    print(f"  ✗ Failed to remove {artifact.name}: {e}")

    # Remove subdirectories
    for subdir_name in subdirs:
        subdir = output_dir / subdir_name
        if subdir.exists() and subdir.is_dir():
            try:
                shutil.rmtree(subdir)
                if verbose:
                    print(f"  ✓ Removed directory: {subdir_name}/")
                removed_count += 1
            except Exception as e:
                if verbose:
                    print(f"  ✗ Failed to remove {subdir_name}/: {e}")

    if verbose:
        print(f"{'='*80}\n")

    return removed_count


def check_existing_checkpoints(output_dir: Path, verbose: bool = True) -> List[Path]:
    """
    Check for existing checkpoints and optionally warn the user.

    Args:
        output_dir: Directory to check for checkpoints
        verbose: Print warning message if checkpoints found

    Returns:
        List of existing checkpoint paths

    Example:
        existing = check_existing_checkpoints(Path("runs/my_experiment"))
        if existing:
            print(f"Found {len(existing)} checkpoints")
    """
    checkpoint_patterns = ['checkpoint_*.pt', 'checkpoint_*.pth', '*.ckpt']
    existing_checkpoints: list[Path] = []

    for pattern in checkpoint_patterns:
        existing_checkpoints.extend(output_dir.glob(pattern))

    if existing_checkpoints and verbose:
        print(f"\n⚠️  Found {len(existing_checkpoints)} existing checkpoint(s)")
        print(f"   Use --clean-start to delete and start fresh\n")

    return existing_checkpoints


def _get_artifact_type(pattern: str) -> str:
    """Get human-readable artifact type from glob pattern."""
    type_map = {
        '*.pt': 'checkpoint',
        '*.pth': 'checkpoint',
        '*.ckpt': 'checkpoint',
        '*.jsonl': 'metrics',
        '*.json': 'config'
    }
    return type_map.get(pattern, 'file')


def handle_clean_start(
    output_dir: Path,
    clean_start: bool,
    patterns: Optional[List[str]] = None,
    subdirs: Optional[List[str]] = None
) -> None:
    """
    Handle the clean-start pattern: clean artifacts if requested, warn if checkpoints exist.

    This is the main convenience function that combines cleaning and checking.

    Args:
        output_dir: Directory to clean or check
        clean_start: Whether to clean artifacts (from args.clean_start)
        patterns: Optional list of file patterns to remove
        subdirs: Optional list of subdirectories to remove

    Example:
        # In your training script:
        parser = argparse.ArgumentParser()
        add_clean_start_argument(parser)
        args = parser.parse_args()

        OUTPUT_DIR = Path("runs/my_experiment")
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        handle_clean_start(OUTPUT_DIR, args.clean_start)
    """
    if clean_start:
        clean_experiment_artifacts(output_dir, patterns=patterns, subdirs=subdirs, verbose=True)
    else:
        check_existing_checkpoints(output_dir, verbose=True)


# ========================================
# README Generation Utilities
# ========================================

def generate_experiment_readme(
    output_dir: Path,
    config: Dict[str, Any],
    experiment_name: str,
    hypothesis: str,
    architecture_notes: Optional[str] = None,
    data_sources: Optional[str] = None,
    expected_outcomes: Optional[str] = None,
    references: Optional[Dict[str, str]] = None
) -> Path:
    """
    Generate a comprehensive README.md for an experiment run.

    Args:
        output_dir: Directory where README.md will be created
        config: Configuration dictionary containing experiment parameters
        experiment_name: Human-readable name for the experiment
        hypothesis: Scientific hypothesis being tested
        architecture_notes: Optional additional architectural details
        data_sources: Optional description of datasets used
        expected_outcomes: Optional description of expected results
        references: Optional dict of reference files (e.g., {'Training Script': '../code/train.py'})

    Returns:
        Path to the created README.md file

    Example:
        config = {
            'experiment_id': 'my_experiment',
            'model': {
                'num_layers': 16,
                'embedding_dim': 1024,
                'num_heads': 16,
                'vocab_size': 256,
                'context_length': 2048
            },
            'training': {
                'batch_size': 1,
                'learning_rate': 0.001,
                'max_iterations': 100000,
                'device': 'cuda:0'
            }
        }

        generate_experiment_readme(
            output_dir=Path("runs/my_experiment"),
            config=config,
            experiment_name="My Experiment",
            hypothesis="Testing whether X leads to Y..."
        )
    """
    readme_path = output_dir / "README.md"

    # Extract model config
    model_cfg = config.get('model', {})
    train_cfg = config.get('training', {})

    # Calculate total parameters if available
    total_params = _calculate_model_params(model_cfg)

    # Generate README content
    content = f"""# {experiment_name}

## Experiment Overview

**Experiment ID**: `{config.get('experiment_id', 'unknown')}`
**Started**: {datetime.now().strftime('%B %d, %Y')}
**Status**: Training Started

## Hypothesis

{hypothesis}

## Architectural Design

### Model Specifications
"""

    # Add model specifications
    if total_params:
        content += f"- **Parameters**: {total_params:,} ({_format_param_count(total_params)})\n"

    if 'num_layers' in model_cfg:
        content += f"- **Architecture**: {model_cfg['num_layers']}-layer transformer\n"
    if 'embedding_dim' in model_cfg:
        content += f"- **Embedding Dimension**: {model_cfg['embedding_dim']}\n"
    if 'num_heads' in model_cfg:
        content += f"- **Attention Heads**: {model_cfg['num_heads']}\n"
    if 'vocab_size' in model_cfg:
        content += f"- **Vocabulary Size**: {model_cfg['vocab_size']}\n"
    if 'context_length' in model_cfg:
        content += f"- **Context Length**: {model_cfg['context_length']} tokens\n"

    content += "\n### Training Configuration\n"

    # Add training configuration
    if 'batch_size' in train_cfg:
        content += f"- **Batch Size**: {train_cfg['batch_size']}\n"
    if 'learning_rate' in train_cfg:
        content += f"- **Learning Rate**: {train_cfg['learning_rate']}\n"
    if 'max_iterations' in train_cfg:
        content += f"- **Max Iterations**: {train_cfg['max_iterations']:,}\n"
    if 'device' in train_cfg:
        device_name = train_cfg['device']
        if 'gpu_name' in config:
            device_name = config['gpu_name']
        content += f"- **Device**: {device_name}\n"

    # Add optional sections
    if architecture_notes:
        content += f"\n## Architecture Notes\n\n{architecture_notes}\n"

    if data_sources:
        content += f"\n## Data Sources\n\n{data_sources}\n"

    # Add curriculum if present
    if 'curriculum' in config:
        content += "\n## Graduated Curriculum Design\n\n"
        content += _format_curriculum(config['curriculum'])

    # Monitoring section
    content += """
## Monitoring & Visualization

### Logs
- **Training Log**: `../../training.log`
- **Dashboard Log**: `../../dashboard.log`
- **Metrics**: `metrics.jsonl` (JSONL format)

"""

    if expected_outcomes:
        content += f"\n## Expected Outcomes\n\n{expected_outcomes}\n"

    # Files section
    content += """
## Files in This Run

- `README.md` - This file
- `config.json` - Complete experiment configuration
- `metrics.jsonl` - Training metrics (loss, GPU, convergence)

"""

    # References section
    if references:
        content += "\n## References\n\n"
        for name, path in references.items():
            content += f"- **{name}**: `{path}`\n"

    # Write README
    with open(readme_path, 'w') as f:
        f.write(content)

    return readme_path


def _calculate_model_params(model_cfg: Dict[str, Any]) -> Optional[int]:
    """
    Calculate total model parameters from configuration.

    Estimates parameters for a transformer model based on:
    - Embedding layers
    - Attention layers
    - Feed-forward layers
    - Layer normalization
    """
    if not all(k in model_cfg for k in ['num_layers', 'embedding_dim', 'num_heads', 'vocab_size']):
        return None

    d_model = model_cfg['embedding_dim']
    n_layers = model_cfg['num_layers']
    vocab_size = model_cfg['vocab_size']

    # Embedding layer
    embedding_params = vocab_size * d_model

    # Per-layer parameters
    # Attention: Q, K, V projections + output projection
    attention_params = 4 * (d_model * d_model)

    # Feed-forward: typically 4*d_model intermediate dimension
    ff_params = 2 * (d_model * 4 * d_model)

    # Layer normalization (2 per layer: pre-attention, pre-ff)
    ln_params = 2 * (2 * d_model)

    layer_params = attention_params + ff_params + ln_params

    # Total
    total = embedding_params + (n_layers * layer_params)

    return total


def _format_param_count(params: int) -> str:
    """Format parameter count in human-readable form (e.g., 403.2M)."""
    if params >= 1_000_000_000:
        return f"{params / 1_000_000_000:.1f}B"
    elif params >= 1_000_000:
        return f"{params / 1_000_000:.1f}M"
    elif params >= 1_000:
        return f"{params / 1_000:.1f}K"
    else:
        return str(params)


def _format_curriculum(curriculum: List[Dict[str, Any]]) -> str:
    """Format curriculum configuration as markdown."""
    content = ""

    for i, level in enumerate(curriculum):
        level_name = level.get('name', f'Level {i}')
        content += f"### {level_name}\n"

        if 'target_tokens' in level:
            content += f"- **Target Tokens**: {level['target_tokens']:,}\n"

        if 'modality_mix' in level:
            mix = level['modality_mix']
            content += f"- **Modality Mix**: "
            modalities = []
            for mod, pct in mix.items():
                modalities.append(f"{int(pct*100)}% {mod}")
            content += ", ".join(modalities) + "\n"

        if 'advancement_threshold' in level:
            content += f"- **Advancement Threshold**: {level['advancement_threshold']*100:.0f}% convergence\n"

        if 'purpose' in level:
            content += f"- **Purpose**: {level['purpose']}\n"

        content += "\n"

    return content


def update_readme_section(
    readme_path: Path,
    section_name: str,
    new_content: str,
    append: bool = False
) -> None:
    """
    Update a specific section in an existing README.md file.

    Args:
        readme_path: Path to the README.md file
        section_name: Name of the section to update (e.g., "Training Progress")
        new_content: New content for the section
        append: If True, append to existing content; if False, replace it

    Example:
        update_readme_section(
            readme_path=Path("runs/my_experiment/README.md"),
            section_name="Training Progress",
            new_content="- Level 0 complete at iteration 500\\n- Level 1 in progress"
        )
    """
    if not readme_path.exists():
        raise FileNotFoundError(f"README not found: {readme_path}")

    with open(readme_path, 'r') as f:
        content = f.read()

    # Find the section
    section_header = f"## {section_name}"

    if section_header not in content:
        # Section doesn't exist, append it
        content += f"\n\n{section_header}\n\n{new_content}\n"
    else:
        # Section exists, update it
        lines = content.split('\n')
        new_lines = []
        in_target_section = False
        section_content_added = False

        for i, line in enumerate(lines):
            if line.startswith('## ') and section_header in line:
                in_target_section = True
                new_lines.append(line)
                new_lines.append('')

                if append:
                    # Keep existing content and append
                    # Find all content until next section
                    j = i + 1
                    while j < len(lines) and not lines[j].startswith('## '):
                        new_lines.append(lines[j])
                        j += 1
                    new_lines.append(new_content)
                else:
                    # Replace content
                    new_lines.append(new_content)

                section_content_added = True

            elif in_target_section and line.startswith('## '):
                in_target_section = False
                new_lines.append(line)
            elif not in_target_section or section_content_added:
                if not (in_target_section and not section_content_added):
                    new_lines.append(line)

        content = '\n'.join(new_lines)

    with open(readme_path, 'w') as f:
        f.write(content)
