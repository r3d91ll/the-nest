# Phase 3 Hierarchical Curriculum - Setup & Run Guide

**Experiment**: Phase 3 Hierarchical Curriculum Pre-Training (Dual Strategy Comparison)
**Updated**: 2025-11-04
**Purpose**: Compare Layer 0 strategies - Spiral (fixed geometry) vs Random (top-k dynamic)

---

## Overview

This experiment compares **two Layer 0 neuron placement strategies**:

1. **hierarchical_spiral** - Fixed geometry mapping (256 neurons in spiral pattern)
2. **hierarchical_random** - Dynamic top-k selection (top 256 most activated)

**Key Design**: Three separate processes
- **Process 1**: Training (spiral or random)
- **Process 2**: Training (the other strategy, optional)
- **Process 3**: Dashboard (monitors both independently)

**For Single GPU Users (like Alberto)**: Run experiments sequentially, not in parallel.

---

## Quick Start (If Everything is Already Set Up)

### For Single GPU Users (One Experiment at a Time)

**Option A: Run Spiral First**
```bash
cd /home/todd/olympus/models/BDH/experiments/hierarchical_spiral
./launch.sh
```

**Option B: Run Random First**
```bash
cd /home/todd/olympus/models/BDH/experiments/hierarchical_random
./launch.sh
```

**Then Launch Dashboard (Separate Terminal)**
```bash
cd /home/todd/olympus/models/BDH
source venv/bin/activate
python -m src.utils.dashboard.app --port 8080
```

Open: **http://localhost:8080**

---

### For Dual GPU Users (Both Experiments in Parallel)

**Terminal 1 - Spiral (GPU 0)**
```bash
cd /home/todd/olympus/models/BDH/experiments/hierarchical_spiral
./launch.sh
```

**Terminal 2 - Random (GPU 1)**
```bash
cd /home/todd/olympus/models/BDH/experiments/hierarchical_random
./launch.sh
```

**Terminal 3 - Dashboard**
```bash
cd /home/todd/olympus/models/BDH
source venv/bin/activate
python -m src.utils.dashboard.app --port 8080
```

---

## Complete Setup Instructions

### 1. Prerequisites

**Hardware Requirements:**
- GPU: NVIDIA GPU with 12+ GB VRAM (tested on RTX A6000)
- RAM: 8+ GB
- Disk: 2+ GB free space

**For Single GPU**: Run one experiment at a time (sequential)
**For Dual GPU**: Run both experiments in parallel

**Software Requirements:**
- Python 3.12+
- PostgreSQL 14+ with pgvector extension
- CUDA 12.x (for GPU support)
- Git

### 2. Environment Setup

**Step 1: Navigate to BDH root**
```bash
cd /home/todd/olympus/models/BDH
```

**Step 2: Activate Python virtual environment**
```bash
source venv/bin/activate
```

**Step 3: Verify dependencies installed**
```bash
pip list | grep -E "torch|psycopg2|numpy"
```

Expected output:
```
numpy                 1.26.x
psycopg2              2.9.x
torch                 2.x.x
```

If missing, install:
```bash
pip install torch numpy psycopg2-binary matplotlib scikit-learn dash dash-bootstrap-components plotly psutil requests
```

### 3. PostgreSQL Database Setup

**Step 1: Verify PostgreSQL is running**
```bash
sudo systemctl status postgresql
```

If not running:
```bash
sudo systemctl start postgresql
```

**Step 2: Check database exists**
```bash
psql -U todd -d bdh_phase3_pretraining -c "SELECT COUNT(*) FROM iterations;"
```

Expected output: `10000` (10,000 iterations)

**Step 3: If database doesn't exist, create it**
```bash
cd /home/todd/olympus/models/BDH/experiments/phase3_hierarchical_curriculum

# Initialize schema
python init_database.py

# Populate with 10,000 iterations (takes ~4 minutes)
python populate_database.py --max-iters 10000
```

**Step 4: Validate database**
```bash
psql -U todd -d bdh_phase3_pretraining << 'EOF'
-- Check iterations
SELECT COUNT(*) FROM iterations;

-- Check operation distribution (should be 25% each)
SELECT operation_type, COUNT(*),
       ROUND(COUNT(*) * 100.0 / 10000, 2) as percentage
FROM iterations
GROUP BY operation_type
ORDER BY operation_type;

-- Check character primitives (should be 2,560,000)
SELECT COUNT(*) FROM iteration_characters;
EOF
```

### 4. Launch Experiments (Three Separate Processes)

#### For Single GPU Users (Alberto's Setup)

**Step 1: Launch First Experiment (e.g., Spiral)**

Terminal 1:
```bash
cd /home/todd/olympus/models/BDH/experiments/hierarchical_spiral
./launch.sh
```

Expected output:
```
==========================================
Hierarchical Spiral Experiment
==========================================
GPU: 0
Strategy: Spiral (fixed geometry)
Output: runs/
==========================================

Training PID: 12345
Monitor: tail -f training.log

Training started successfully!
```

**Step 2: Launch Dashboard (Separate Process)**

Terminal 2:
```bash
cd /home/todd/olympus/models/BDH
source venv/bin/activate
python -m src.utils.dashboard.app --port 8080
```

Dashboard will be available at: **http://localhost:8080**

**Step 3: (Optional) Launch Second Experiment After First Completes**

After spiral experiment finishes (reaches 90% convergence), launch random:

Terminal 1 (reuse):
```bash
cd /home/todd/olympus/models/BDH/experiments/hierarchical_random
./launch.sh
```

**Dashboard continues running** - it will automatically detect the new experiment.

---

#### For Dual GPU Users (Parallel Execution)

**Terminal 1 - Spiral on GPU 0**
```bash
cd /home/todd/olympus/models/BDH/experiments/hierarchical_spiral
./launch.sh
```

**Terminal 2 - Random on GPU 1**
```bash
cd /home/todd/olympus/models/BDH/experiments/hierarchical_random
./launch.sh
```

**Terminal 3 - Dashboard**
```bash
cd /home/todd/olympus/models/BDH
source venv/bin/activate
python -m src.utils.dashboard.app --port 8080
```

Both experiments will run simultaneously, dashboard monitors both.

---

### 5. Monitor Training

#### Option 1: Dashboard (Recommended)

Open in browser: **http://localhost:8080**

The dashboard shows:
- Both experiments (spiral and random)
- Real-time loss curves
- Training iteration count
- GPU/CPU utilization
- Model architecture details

Auto-refreshes every 10 seconds.

#### Option 2: Training Logs

**Spiral experiment:**
```bash
tail -f /home/todd/olympus/models/BDH/experiments/hierarchical_spiral/training.log
```

**Random experiment:**
```bash
tail -f /home/todd/olympus/models/BDH/experiments/hierarchical_random/training.log
```

Expected output:
```
Iter     Epoch  Loss       LR         Conv%    Time
--------------------------------------------------------------------------------
100      1      1.7362     0.000300   ---      34.5s
200      1      0.6310     0.000300   ---      69.1s

  Baseline loss set: 1.7362

300      1      0.4821     0.000300   12.3%    103.7s
400      1      0.3215     0.000300   32.1%    138.2s
```

#### Option 3: GPU Monitoring

```bash
watch -n 2 nvidia-smi
```

**Single GPU (sequential):**
- GPU 0: 100% utilization, ~12 GB memory used

**Dual GPU (parallel):**
- GPU 0: 100% utilization, ~12 GB memory (spiral)
- GPU 1: 100% utilization, ~12 GB memory (random)

---

### 6. Check Training Progress

**View latest metrics (Spiral):**
```bash
tail -20 /home/todd/olympus/models/BDH/experiments/hierarchical_spiral/runs/run_*/metrics.jsonl
```

**View latest metrics (Random):**
```bash
tail -20 /home/todd/olympus/models/BDH/experiments/hierarchical_random/runs/run_*/metrics.jsonl
```

**Check checkpoint saves:**
```bash
ls -lh /home/todd/olympus/models/BDH/experiments/hierarchical_spiral/runs/run_*/checkpoints/
ls -lh /home/todd/olympus/models/BDH/experiments/hierarchical_random/runs/run_*/checkpoints/
```

Checkpoints saved every 5,000 iterations:
- `checkpoint_iter_5000.pt`
- `checkpoint_iter_10000.pt`
- `checkpoint_latest.pt` (most recent)

**Check running processes:**
```bash
ps aux | grep train.py
```

---

### 7. Stop Training

#### Stop Individual Experiment

**Find process:**
```bash
ps aux | grep "[p]ython.*train.py"
```

**Kill specific experiment:**
```bash
kill <PID>
```

#### Stop All Training

```bash
pkill -f "train.py"
```

#### Stop Dashboard

```bash
pkill -f "dashboard.app"
```

#### Stop Everything (All Experiments + Dashboard)

```bash
pkill -f "train.py"
pkill -f "dashboard.app"
```

---

## Experiment Details

### Two Strategies Compared

#### 1. Hierarchical Spiral (Fixed Geometry)

**Location**: `/home/todd/olympus/models/BDH/experiments/hierarchical_spiral/`

**Strategy**: 256 neurons in fixed spatial positions (spiral pattern)
- Each byte (0-255) always activates **same neuron position**
- Spatial relationships preserved
- Fully deterministic

**Hypothesis**: Stable geometry → faster convergence

**Key Feature**: Geometric prior (hand-designed primitive placement)

---

#### 2. Hierarchical Random (Top-K Dynamic)

**Location**: `/home/todd/olympus/models/BDH/experiments/hierarchical_random/`

**Strategy**: Top-k 256 most activated neurons (dynamic)
- Neuron selection changes based on activation strength
- Model "chooses" its own primitives
- Adaptive per iteration

**Hypothesis**: Flexibility → better final loss

**Key Feature**: Learned primitives (model-selected placement)

---

### Controlled Comparison

**Both experiments are IDENTICAL except for Layer 0 strategy:**

| Feature | Spiral | Random |
|---------|--------|--------|
| Dataset | PostgreSQL (10k iterations) | **Same** |
| Iteration Order | `iteration_order.json` (seed=42) | **Same** |
| Batch Size | 8 | Same |
| Learning Rate | 3e-4 | Same |
| Max Iterations | 100,000 | Same |
| Model Architecture | 6L × 256D × 4H (25M params) | Same |
| Auto-Stop | 90% convergence | Same |
| **Layer 0 Strategy** | **Fixed geometry** | **Top-k dynamic** |

**Only difference**: How Layer 0 selects its 256 neurons

---

## Auto-Stop at 90% Convergence

**Both experiments automatically stop when they reach 90% convergence.**

**Calculation:**
```
Convergence % = ((Initial Loss - Current Loss) / Initial Loss) × 100
```

**Tracking:**
- Baseline loss set at iteration 10 (for stability)
- Moving average window: 100 iterations (smooth out noise)
- Check starts: Iteration 1000
- Stops when: `convergence >= 90.0%`

**Example:**
```
Initial loss (iter 10): 2.0134
Current loss (iter 5234): 0.2013
Convergence: ((2.0134 - 0.2013) / 2.0134) × 100 = 90.0%
→ Auto-stops at iteration 5,234
```

**Benefit**: Training completes when model has learned sufficiently, saving compute time.

---

## Configuration Details

### Model Architecture (Both Experiments)

```
Layers:              6
Embedding dimension: 256
Attention heads:     4
Neurons per head:    8,192
MLP multiplier:      128
Vocabulary:          256 (byte-level)
Parameters:          ~25.3M

Layer 0 constraint:  ENABLED (256 neurons)
```

### Training Hyperparameters (Both Experiments)

```
Max iterations:      100,000 (auto-stops at 90% convergence)
Batch size:          8
Learning rate:       3e-4
Optimizer:           AdamW (β1=0.9, β2=0.95, weight_decay=0.1)
Checkpoint interval: 5,000 iterations
Print interval:      100 iterations
Sequence length:     256 bytes
```

### Dataset Properties (Both Experiments)

```
Source:              PostgreSQL (bdh_phase3_pretraining)
Total iterations:    10,000
Sequence length:     256 bytes
Corpus size:         27 MB (72 documents)
Cache:               In-memory (all 10k iterations loaded)
Iteration order:     Fixed (iteration_order.json, seed=42)
```

---

## Troubleshooting

### Problem: "CUDA out of memory"

**Cause**: GPU doesn't have enough VRAM

**Solution**: This experiment is already configured for 12GB GPUs (batch size 8)

If still OOM on smaller GPU:
```bash
# Edit the experiment's launch.sh
nano /home/todd/olympus/models/BDH/experiments/hierarchical_spiral/launch.sh

# Change BATCH_SIZE
BATCH_SIZE=4  # Or even 2 for very small GPUs
```

Restart:
```bash
cd /home/todd/olympus/models/BDH/experiments/hierarchical_spiral
./launch.sh
```

### Problem: "No module named 'torch'"

**Cause**: Virtual environment not activated

**Solution**:
```bash
cd /home/todd/olympus/models/BDH
source venv/bin/activate
```

Verify:
```bash
which python
# Should show: /home/todd/olympus/models/BDH/venv/bin/python
```

### Problem: "Database does not exist"

**Cause**: PostgreSQL database not initialized

**Solution**:
```bash
cd /home/todd/olympus/models/BDH/experiments/phase3_hierarchical_curriculum
python init_database.py
python populate_database.py --max-iters 10000
```

### Problem: "Port 8080 already in use"

**Cause**: Dashboard already running

**Solution 1**: Kill existing dashboard
```bash
lsof -ti:8080 | xargs kill
```

**Solution 2**: Use different port
```bash
python -m src.utils.dashboard.app --port 8081
```

### Problem: Dashboard shows no experiments

**Cause**: Metrics files not created yet

**Solution**:
- Wait 60-120 seconds after training starts
- Check metrics file exists:
  ```bash
  ls /home/todd/olympus/models/BDH/experiments/hierarchical_spiral/runs/run_*/metrics.jsonl
  ```
- Refresh dashboard page (auto-refreshes every 10 seconds)

### Problem: "Training very slow (CPU only)"

**Cause**: CUDA not available or not using GPU

**Check**:
```bash
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

If False:
1. Check NVIDIA drivers: `nvidia-smi`
2. Check CUDA toolkit: `nvcc --version`
3. Reinstall PyTorch with CUDA support

---

## Expected Timeline

### Single GPU (Sequential Experiments)

**Per experiment**:
- ~350 iterations/minute (with batch size 8 on RTX A6000)
- Auto-stops at 90% convergence (typically 5,000-15,000 iterations)
- Expected time: **30 minutes to 2 hours per experiment**

**Total time** (both experiments):
- **1-4 hours** (if both run sequentially and converge early)
- Could be longer if convergence is slow

### Dual GPU (Parallel Experiments)

**Both experiments run simultaneously**:
- Same per-experiment timeline as above
- **Total wall-clock time: 30 minutes to 2 hours** (same as one experiment)
- Finishes when the slower experiment reaches 90% convergence

**Key Benefit of Auto-Stop**: May finish in 1-2 hours instead of 6-8 hours (if running to max iterations)

---

## Files and Directories

```
experiments/
├── hierarchical_spiral/              # Experiment 1 (GPU 0)
│   ├── README.md                    # Spiral strategy documentation
│   ├── launch.sh                    # Training launcher (independent)
│   ├── train.py                     # Training script
│   ├── phase3_dataset.py            # Dataset loader
│   ├── iteration_order.json         # Fixed shuffle (seed=42)
│   ├── data/                        # Symlink to corpus
│   ├── training.log                 # Training output
│   └── runs/
│       └── run_YYYYMMDD_HHMMSS/
│           ├── metrics.jsonl        # For dashboard
│           ├── config.json          # Model config
│           ├── README.md            # Auto-generated
│           └── checkpoints/
│
├── hierarchical_random/              # Experiment 2 (GPU 1 or sequential)
│   ├── README.md                    # Random strategy documentation
│   ├── launch.sh                    # Training launcher (independent)
│   ├── train.py                     # Training script
│   ├── phase3_dataset.py            # Dataset loader
│   ├── iteration_order.json         # Fixed shuffle (seed=42, SAME as spiral)
│   ├── data/                        # Symlink to corpus
│   ├── training.log                 # Training output
│   └── runs/
│       └── run_YYYYMMDD_HHMMSS/
│           ├── metrics.jsonl        # For dashboard
│           ├── config.json          # Model config
│           ├── README.md            # Auto-generated
│           └── checkpoints/
│
├── phase3_hierarchical_curriculum/   # Shared resources
│   ├── ALBERTO.md                   # This file
│   ├── README.md                    # Original experiment design
│   ├── init_database.py             # Database setup
│   ├── populate_database.py         # Database population
│   ├── schema.sql                   # PostgreSQL schema
│   ├── data/                        # Corpus files (72 documents)
│   ├── components/                  # Iteration constructor
│   └── primitives/                  # Data structures
│
└── DUAL_LAUNCH_GUIDE.md              # Quick reference for dual launch
```

---

## Key Commands Reference

### For Single GPU Users (Sequential)

```bash
# Launch first experiment (spiral)
cd /home/todd/olympus/models/BDH/experiments/hierarchical_spiral
./launch.sh

# Launch dashboard (separate terminal)
cd /home/todd/olympus/models/BDH
source venv/bin/activate
python -m src.utils.dashboard.app --port 8080

# Monitor spiral training
tail -f /home/todd/olympus/models/BDH/experiments/hierarchical_spiral/training.log

# After spiral completes, launch random
cd /home/todd/olympus/models/BDH/experiments/hierarchical_random
./launch.sh

# Monitor random training
tail -f /home/todd/olympus/models/BDH/experiments/hierarchical_random/training.log

# Monitor GPU
watch -n 2 nvidia-smi

# Stop training
ps aux | grep train.py  # Find PID
kill <PID>

# Stop dashboard
pkill -f "dashboard.app"
```

### For Dual GPU Users (Parallel)

```bash
# Terminal 1 - Spiral (GPU 0)
cd /home/todd/olympus/models/BDH/experiments/hierarchical_spiral
./launch.sh

# Terminal 2 - Random (GPU 1)
cd /home/todd/olympus/models/BDH/experiments/hierarchical_random
./launch.sh

# Terminal 3 - Dashboard
cd /home/todd/olympus/models/BDH
source venv/bin/activate
python -m src.utils.dashboard.app --port 8080

# Monitor both
tail -f /home/todd/olympus/models/BDH/experiments/hierarchical_spiral/training.log
tail -f /home/todd/olympus/models/BDH/experiments/hierarchical_random/training.log

# Check GPUs
watch -n 2 nvidia-smi

# Stop all
pkill -f "train.py"
pkill -f "dashboard.app"
```

---

## Analysis After Completion

### Compare Results

**Questions to answer:**
1. Which strategy converged first (iterations to 90%)?
2. Which achieved lower final loss?
3. Which had smoother loss trajectory?
4. What does this tell us about primitive geometry?

**Interpretation:**
- **If Spiral wins**: Fixed geometry provides learning benefits (stable primitives)
- **If Random wins**: Dynamic adaptation optimizes better (learned primitives)
- **If equivalent**: Constraint matters more than specific placement strategy

### View Metrics

**Spiral final metrics:**
```bash
tail -100 /home/todd/olympus/models/BDH/experiments/hierarchical_spiral/runs/run_*/metrics.jsonl
```

**Random final metrics:**
```bash
tail -100 /home/todd/olympus/models/BDH/experiments/hierarchical_random/runs/run_*/metrics.jsonl
```

---

## Contact

For questions or issues, see:
- **Dual Launch Guide**: `/home/todd/olympus/models/BDH/experiments/DUAL_LAUNCH_GUIDE.md`
- **Spiral Experiment**: `/home/todd/olympus/models/BDH/experiments/hierarchical_spiral/README.md`
- **Random Experiment**: `/home/todd/olympus/models/BDH/experiments/hierarchical_random/README.md`
- **Phase 3 Design**: `/home/todd/olympus/models/BDH/experiments/phase3_hierarchical_curriculum/README.md`
- **Training Pipeline**: `/home/todd/olympus/models/BDH/TRAINING_PIPELINE_ARCHITECTURE.md`

---

**Document updated**: 2025-11-04
**Experiment type**: Dual strategy comparison (Spiral vs Random)
**Launch pattern**: Three separate processes (Training × 2, Dashboard × 1)
**For single GPU**: Run experiments sequentially
**For dual GPU**: Run experiments in parallel
