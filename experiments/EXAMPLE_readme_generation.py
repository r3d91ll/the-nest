#!/usr/bin/env python3
"""
Example: Using the experiment_utils README generation pattern

This demonstrates how to automatically generate comprehensive README.md
files for experiment runs instead of manually writing them.
"""

from pathlib import Path
from experiment_utils import generate_experiment_readme, update_readme_section


def basic_example():
    """Basic README generation for a simple experiment."""

    # Define your experiment configuration
    config = {
        'experiment_id': 'text_baseline',
        'model': {
            'num_layers': 16,
            'embedding_dim': 1024,
            'num_heads': 16,
            'vocab_size': 256,
            'context_length': 2048
        },
        'training': {
            'batch_size': 4,
            'learning_rate': 0.001,
            'max_iterations': 100000,
            'device': 'cuda:0'
        },
        'gpu_name': 'NVIDIA RTX A6000 (48GB)'
    }

    # Setup output directory
    OUTPUT_DIR = Path("runs/text_baseline")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Generate README in one line!
    readme_path = generate_experiment_readme(
        output_dir=OUTPUT_DIR,
        config=config,
        experiment_name="Text Baseline Training",
        hypothesis="Testing baseline transformer performance on text-only data."
    )

    print(f"✓ README generated: {readme_path}")


def curriculum_example():
    """README generation for a curriculum-based experiment."""

    # Configuration with curriculum
    config = {
        'experiment_id': 'liberal_education',
        'model': {
            'num_layers': 16,
            'embedding_dim': 1024,
            'num_heads': 16,
            'vocab_size': 256,
            'context_length': 2048  # Will scale with curriculum
        },
        'training': {
            'batch_size': 1,
            'learning_rate': 0.001,
            'max_iterations': 100000,
            'device': 'cuda:0'
        },
        'gpu_name': 'NVIDIA RTX A6000 (48GB)',

        # Curriculum specification
        'curriculum': [
            {
                'name': 'Level 0: Foundations (Preschool)',
                'target_tokens': 300000,
                'modality_mix': {'image': 0.33, 'audio': 0.33, 'text': 0.34},
                'advancement_threshold': 0.50,
                'purpose': 'Establish basic multimodal grounding'
            },
            {
                'name': 'Level 1: Early Literacy (Kindergarten)',
                'target_tokens': 250000,
                'modality_mix': {'image': 0.33, 'audio': 0.33, 'text': 0.34},
                'advancement_threshold': 0.55,
                'purpose': 'Balanced multimodal reinforcement'
            },
            {
                'name': 'Level 2: Elementary',
                'target_tokens': 200000,
                'modality_mix': {'image': 0.30, 'audio': 0.30, 'text': 0.40},
                'advancement_threshold': 0.60,
                'purpose': 'Begin text emphasis while maintaining multimodal links'
            }
        ]
    }

    OUTPUT_DIR = Path("runs/liberal_education")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Generate comprehensive README with all sections
    readme_path = generate_experiment_readme(
        output_dir=OUTPUT_DIR,
        config=config,
        experiment_name="Liberal Education Curriculum Training",
        hypothesis="""
**Core Claim**: Broad foundational education creates richer, more adaptable
representations than narrow specialist training.

This experiment tests whether a graduated curriculum that progresses from
broad multimodal foundations (Preschool) to focused text specialization (College)
produces better cross-modal understanding and abstraction capabilities than
traditional training approaches.
""",
        architecture_notes="""
**Key Innovation**: Progress at ~60% convergence to prevent pathway lock-in.

Traditional training pushes models to 95%+ convergence, which can create rigid
representations. This curriculum:
1. Advances when models show stable understanding (50-80% convergence)
2. Reinforces earlier abstractions with higher-level concepts
3. Leaves 20% headroom at final level for downstream specialization
""",
        data_sources="""
### Images
- **Dataset**: COCO 2017
- **Encoding**: 28×28 grayscale grids, quantized to 0-9 (ARC-style format)
- **Captions**: MS COCO image descriptions

### Audio
- **Datasets**: LibriSpeech (speech) + ESC-50 (environmental sounds)
- **Encoding**: 28×28 mel-spectrograms, quantized to 0-9
- **Transcripts**: LibriSpeech transcriptions

### Text
- **Sources**: COCO captions + LibriSpeech transcripts
- **Processing**: Tokenized sequences
""",
        expected_outcomes="""
### Primary Hypothesis
Models trained with graduated curriculum will show:
1. **Richer Abstractions**: Better cross-modal understanding
2. **Transfer Capability**: Stronger performance on out-of-distribution tasks
3. **Plasticity Preservation**: 20% headroom enables efficient fine-tuning

### Comparison Points
Future work will compare against:
- Baseline: Single-stage training to convergence
- Specialist: Text-only training from start
- ARC Evaluation: Test on actual ARC tasks to validate abstraction quality
""",
        references={
            'Training Script': '../code/train_liberal_education.py',
            'Launch Script': '../launch_with_dashboard.sh',
            'Data Pipeline': '../code/process_multimodal_data.py',
            'Live Monitor': '../../dashboard/live_monitor.py'
        }
    )

    print(f"✓ Comprehensive README generated: {readme_path}")


def update_example():
    """Example of updating README sections during training."""

    readme_path = Path("runs/liberal_education/README.md")

    # Update training progress section
    progress_update = """
### Completed Levels

#### Level 0: Foundations (Preschool) ✅
- **Iterations**: 0-500
- **Final Loss**: 0.0017
- **Convergence**: 52.4% (threshold: 50.0%)
- **Checkpoint**: `checkpoint_level_0_iter_500.pt`

#### Level 1: Early Literacy (Kindergarten) 🔄
- **Current Status**: In Progress (~iteration 1380+)
- **Current Loss**: ~0.0003
- **Current Convergence**: ~43.2% (need 55.0%)
- **Trend**: Steadily improving
"""

    update_readme_section(
        readme_path=readme_path,
        section_name="Training Progress",
        new_content=progress_update
    )

    print(f"✓ Updated Training Progress section in {readme_path}")


def integration_example():
    """Full integration in a training script."""

    # At the start of training, generate README
    config = {
        'experiment_id': 'my_experiment',
        'model': {'num_layers': 12, 'embedding_dim': 768, 'num_heads': 12, 'vocab_size': 50257, 'context_length': 1024},
        'training': {'batch_size': 8, 'learning_rate': 0.0001, 'max_iterations': 50000, 'device': 'cuda:0'}
    }

    OUTPUT_DIR = Path("runs/my_experiment")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Generate README
    readme_path = generate_experiment_readme(
        output_dir=OUTPUT_DIR,
        config=config,
        experiment_name="My Experiment",
        hypothesis="Testing XYZ hypothesis..."
    )

    # During training, update progress
    # (This would be called periodically in your training loop)
    for iteration in [1000, 2000, 3000]:
        progress = f"- Iteration {iteration}: Loss = {0.5 - iteration*0.0001:.4f}\n"
        update_readme_section(
            readme_path=readme_path,
            section_name="Training Progress",
            new_content=progress,
            append=True  # Append to existing progress
        )

    print(f"✓ Training progress logged to {readme_path}")


# ========================================
# MIGRATION GUIDE
# ========================================
"""
To add README auto-generation to your training script:

1. Add import at the top:
   from experiment_utils import generate_experiment_readme, update_readme_section

2. After defining your config and OUTPUT_DIR, add:

   config = {
       'experiment_id': 'my_experiment',
       'model': {...},
       'training': {...}
   }

   OUTPUT_DIR = Path("runs/my_experiment")
   OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

   # Generate README
   readme_path = generate_experiment_readme(
       output_dir=OUTPUT_DIR,
       config=config,
       experiment_name="My Experiment Name",
       hypothesis="The scientific claim being tested...",
       # Optional: add data_sources, expected_outcomes, references, etc.
   )

3. (Optional) During training, update progress:

   if iteration % 500 == 0:
       progress = f"- Iteration {iteration}: Loss = {loss:.4f}\\n"
       update_readme_section(
           readme_path=readme_path,
           section_name="Training Progress",
           new_content=progress,
           append=True
       )

That's it! You now have comprehensive, auto-generated documentation.
"""


# ========================================
# WHAT IT GENERATES
# ========================================
"""
The generated README.md includes:

✓ Experiment Overview (ID, date, status)
✓ Scientific Hypothesis (why are we running this?)
✓ Model Architecture (auto-calculated parameter count!)
✓ Training Configuration (batch size, LR, iterations, device)
✓ Curriculum Design (if provided)
✓ Data Sources (if provided)
✓ Monitoring URLs and log paths
✓ Expected Outcomes (if provided)
✓ File Inventory (checkpoints, metrics, configs)
✓ References (scripts, pipelines, related files)

All in a consistent, professional markdown format!
"""


if __name__ == "__main__":
    print("=" * 80)
    print("README Generation Examples")
    print("=" * 80)
    print("\nRun the functions above to see how README auto-generation works!")
    print("\nAvailable examples:")
    print("  - basic_example()          : Simple README for basic experiments")
    print("  - curriculum_example()     : Comprehensive README with curriculum")
    print("  - update_example()         : Update README sections during training")
    print("  - integration_example()    : Full integration in training script")
