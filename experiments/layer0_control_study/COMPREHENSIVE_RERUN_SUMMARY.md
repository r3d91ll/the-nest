# Layer 0 Control Study - Comprehensive Curriculum Rerun

**Created**: 2025-11-04
**Status**: Ready to launch

## Changes Made

### 1. Dataset Upgrade
- **Old**: `bdh_phase3_pretraining` (10,000 samples, 27 MB, counting primitives only)
- **New**: `bdh_comprehensive_curriculum` (67,575 samples, 50.11 MB, 10-level curriculum)

**Dataset Contents**:
- **Level 0**: Foundations (3,000 samples) - Math primitives, syllables
- **Level 1**: Early Literacy (141 samples) - Alice, Shakespeare
- **Level 2**: Intermediate Language (3,000 samples) - Python code, OS commands
- **Level 3**: Early War & Peace (551 samples) - Chapters 1-100
- **Level 4**: Technical Domains (15,000 samples) - Full Python dataset, vocabulary
- **Level 5**: Cross-Modal (20,000 samples) - Full COCO captions (72MB), audio transcripts
- **Level 6**: Abstract Reasoning I (3,626 samples) - GSM8K, MATH
- **Level 7**: Abstract Reasoning II (4,998 samples) - ARC, MATH test
- **Level 8**: Mid War & Peace (2,259 samples) - Chapters 101-250
- **Level 9**: Expert Integration (15,000 samples) - Phonetics, final chapters

### 2. Training Configuration Updates

| Parameter | Old | New |
|-----------|-----|-----|
| **Convergence Target** | 90% | **95%** |
| **Checkpoint Interval** | 5000 iterations | **1000 iterations** |
| **Chunk Size** | 512 bytes | **2048 bytes** |

### 3. Experiment Organization

**Old naming**: Timestamped runs (`run_20251104_194750`, `run_20251104_194752`)
**New naming**: Semantic experiment names

- `layer0_case_study_baseline` - No Layer 0 constraint (strategy='none')
- `layer0_case_study_256Limited` - 256 neuron constraint (strategy='random')

### 4. Checkpoint Management

**Auto-cleanup**: Only checkpoints at 1000-iteration intervals are kept
- Keeps: `checkpoint_iter_1000.pt`, `checkpoint_iter_2000.pt`, etc.
- Deletes: All other checkpoints automatically
- Saves: `checkpoint_latest.pt` for resume capability

### 5. Code Changes (`train.py`)

#### Dataset Loading
```python
dataset = Phase3Dataset(
    db_name='bdh_comprehensive_curriculum',  # Changed from bdh_phase3_pretraining
    db_user='todd',
    sequence_length=256,
    cache_in_memory=True,
    iteration_order_file=args.iteration_order_file
)
```

#### Output Directory
```python
if args.strategy == 'none':
    experiment_name = 'layer0_case_study_baseline'
else:
    experiment_name = 'layer0_case_study_256Limited'

output_dir = Path(args.output_dir) / experiment_name
```

#### Convergence Threshold
```python
convergence_threshold = 0.95  # Changed from 0.90
```

#### Checkpoint Saving (with auto-cleanup)
```python
def save_checkpoint(model, optimizer, iteration, loss, output_dir):
    # ... save checkpoint ...

    # Clean up non-1000-interval checkpoints
    for ckpt_file in checkpoint_dir.glob("checkpoint_iter_*.pt"):
        iter_num = int(ckpt_file.stem.split('_')[-1])
        if iter_num % 1000 != 0:
            ckpt_file.unlink()  # Delete
```

## Launch Instructions

### Quick Start
```bash
cd /home/todd/olympus/models/BDH/experiments/layer0_control_study/code
./launch_comprehensive.sh
```

This will:
1. Clean old experiment directories
2. Launch **baseline** experiment on GPU 0
3. Launch **256 Limited** experiment on GPU 1
4. Both train to 95% convergence with checkpoints every 1000 iterations

### Manual Launch (if needed)

**Baseline (No Constraint)**:
```bash
cd /home/todd/olympus/models/BDH/experiments/layer0_control_study/code
source ../../../venv/bin/activate

python train.py \
    --strategy none \
    --device-id 0 \
    --iteration-order-file ../../training-datasets/comprehensive_iteration_order.json \
    --max-iters 100000 \
    --batch-size 1 \
    --lr 3e-4 \
    --checkpoint-interval 1000 \
    --clean-start
```

**256 Limited (Random Top-K)**:
```bash
python train.py \
    --strategy random \
    --device-id 1 \
    --iteration-order-file ../../training-datasets/comprehensive_iteration_order.json \
    --max-iters 100000 \
    --batch-size 1 \
    --lr 3e-4 \
    --checkpoint-interval 1000 \
    --clean-start
```

## Monitoring

### Training Logs
```bash
tail -f ../runs/layer0_case_study_baseline.log
tail -f ../runs/layer0_case_study_256Limited.log
```

### GPU Utilization
```bash
watch -n 1 nvidia-smi
```

### Dashboards (launch after ~480 seconds)
```bash
cd /home/todd/olympus/models/BDH

# Baseline dashboard (port 8054)
python -m src.utils.dashboard.live_monitor \
    --experiment layer0_control_study/runs/layer0_case_study_baseline \
    --port 8054

# 256 Limited dashboard (port 8055)
python -m src.utils.dashboard.live_monitor \
    --experiment layer0_control_study/runs/layer0_case_study_256Limited \
    --port 8055
```

URLs:
- Baseline: http://localhost:8054
- 256 Limited: http://localhost:8055

## Expected Outputs

### Directory Structure
```
layer0_control_study/runs/
├── layer0_case_study_baseline/
│   ├── config.json
│   ├── metrics.jsonl
│   ├── README.md
│   └── checkpoints/
│       ├── checkpoint_iter_1000.pt
│       ├── checkpoint_iter_2000.pt
│       ├── checkpoint_iter_3000.pt
│       └── checkpoint_latest.pt
└── layer0_case_study_256Limited/
    ├── config.json
    ├── metrics.jsonl
    ├── README.md
    └── checkpoints/
        ├── checkpoint_iter_1000.pt
        ├── checkpoint_iter_2000.pt
        ├── checkpoint_iter_3000.pt
        └── checkpoint_latest.pt
```

### Checkpoint Files
- **Every 1000 iterations**: Saved automatically
- **Non-1000 intervals**: Auto-deleted to save disk space
- **Final checkpoint**: At 95% convergence or max_iters

### Metrics Files (`metrics.jsonl`)
Each line contains:
```json
{
  "iteration": 1000,
  "timestamp": 1730762400.0,
  "loss": 2.456,
  "lr": 0.0003,
  "elapsed_time": 806.5,
  "epoch": 1,
  "convergence_pct": 55.8,
  "layer_activations": {
    "L0": {"mean": 1.23, "max": 89.3, "sparsity": 45.2},
    ...
  }
}
```

## Comparison to Previous Run

| Metric | Previous (Small Dataset) | New (Comprehensive) |
|--------|--------------------------|---------------------|
| **Dataset Size** | 27 MB | **50.11 MB** (1.85x larger) |
| **Total Samples** | 10,000 | **67,575** (6.76x more) |
| **Convergence Target** | 90% | **95%** |
| **Checkpoint Interval** | 5000 iters | **1000 iters** |
| **Content Diversity** | Counting primitives only | **10-level curriculum** |
| **Chunk Size** | 512 bytes | **2048 bytes** |

## Expected Results

With the comprehensive curriculum:

1. **Better Language Generation**: Models should generate coherent text (not gibberish)
2. **Cross-Modal Learning**: Exposure to audio, images, phonetics
3. **Rich Math Reasoning**: GSM8K + MATH competition problems
4. **Literary Understanding**: War and Peace (365 chapters), Shakespeare, Alice
5. **Code Comprehension**: Full Python training set (5.1 MB)

## Previous Run Results (Small Dataset)

For reference, the previous run on the small dataset showed:

| Model | Convergence | Iterations | Final Loss |
|-------|-------------|------------|------------|
| **256 Limited** | **94.9%** | **3,691** | **0.2832** |
| **Baseline** | 90.0% | 4,646 | 0.5535 |

**Hypothesis confirmed**: 256 constraint improved learning by 21% faster convergence

## Notes

- Both experiments use the same iteration order (reproducibility)
- Auto-stops at 95% convergence
- Checkpoints every 1000 iterations (auto-cleanup)
- Dashboard-ready metrics logging
- Comprehensive curriculum for realistic language learning
