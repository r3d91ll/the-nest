# Phase 3 Hierarchical Curriculum - Setup & Run Guide

**Experiment**: Phase 3 Hierarchical Curriculum Pre-Training
**Status**: Currently running (started 2025-11-04)
**Purpose**: Train BDH model with Layer 0 primitive constraint on foundational skills

---

## Quick Start (If Everything is Already Set Up)

If the environment and database are already configured:

```bash
cd /home/todd/olympus/models/BDH/experiments/phase3_hierarchical_curriculum
./launch_training.sh
```

Then open: **<http://localhost:8050>** for live monitoring.

---

## Complete Setup Instructions

### 1. Prerequisites

**Hardware Requirements:**

- GPU: NVIDIA GPU with 12+ GB VRAM (tested on RTX A6000)
- RAM: 8+ GB
- Disk: 2+ GB free space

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

### 4. Launch Training

**Step 1: Navigate to experiment directory**

```bash
cd /home/todd/olympus/models/BDH/experiments/phase3_hierarchical_curriculum
```

**Step 2: Check GPU availability**

```bash
nvidia-smi
```

Verify:

- GPU 0 or GPU 1 has at least 12 GB free memory
- CUDA version shows (12.x)

**Step 3: Launch training with dashboard**

```bash
./launch_training.sh
```

This will:

1. Start training in background (100,000 iterations)
2. Wait 60 seconds for metrics files to be created
3. Launch dashboard on <http://localhost:8050>
4. Display monitoring URLs and process IDs

**Expected output:**

```
=======================================================================
Phase 3: Hierarchical Curriculum Pre-Training
=======================================================================

Configuration:
  Max iterations: 100000
  Batch size: 8
  Learning rate: 0.0003
  Layer 0 constraint: ENABLED (256 center neurons)
  Dashboard port: 8050

Starting training...
Training PID: 12345

Waiting 60 seconds for metrics files to be created...
Run directory: runs/run_20251104_HHMMSS

Launching dashboard...
Dashboard PID: 12346

=======================================================================
✓ Phase 3 Training Launched Successfully
=======================================================================

Monitoring:
  Dashboard: http://localhost:8050
  Training log: tail -f training.log
  Dashboard log: tail -f dashboard.log

Training info:
  Process ID: 12345
  Output: runs/run_20251104_HHMMSS
  PostgreSQL: bdh_phase3_pretraining (10,000 iterations)

To stop:
  kill 12345  # Stop training
  kill 12346   # Stop dashboard
=======================================================================
```

### 5. Monitor Training

**Option 1: Dashboard (Recommended)**

Open in browser: **<http://localhost:8050>**

The dashboard shows:

- Real-time loss curves
- Training iteration count
- GPU/CPU utilization
- Layer activation patterns (3D visualization)
- Model architecture details

Auto-refreshes every 5 seconds.

**Option 2: Training Log**

```bash
tail -f training.log
```

Expected output:

```
Iter     Epoch  Loss       LR         Time
----------------------------------------------------------------------
100      1      1.7362     0.000300   34.5s
200      1      0.6310     0.000300   69.1s
300      1      0.4821     0.000300   103.7s
```

**Option 3: GPU Monitoring**

```bash
watch -n 2 nvidia-smi
```

Expected:

- GPU 0: 100% utilization, 12 GB memory used
- Temperature: 70-90°C (normal under load)
- Power: 250-300W

**Option 4: Unified Dashboard (Gallery View)**

If running the unified dashboard:

```bash
cd /home/todd/olympus/models/BDH
source venv/bin/activate
python -m src.utils.dashboard.app --port 8080
```

Open: **<http://localhost:8080>**

This shows all experiments in a gallery view with status indicators.

### 6. Check Training Progress

**View latest metrics:**

```bash
tail -20 runs/run_20251104_HHMMSS/metrics.jsonl
```

**Check checkpoint saves:**

```bash
ls -lh runs/run_20251104_HHMMSS/checkpoints/
```

Checkpoints saved every 5,000 iterations:

- `checkpoint_iter_5000.pt`
- `checkpoint_iter_10000.pt`
- `checkpoint_latest.pt` (most recent)

**Monitor database queries:**

```bash
# Check if dataset is being read
ps aux | grep python | grep train.py
```

### 7. Stop Training

**Method 1: Use PIDs from launch output**

```bash
kill 12345  # Stop training
kill 12346  # Stop dashboard
```

**Method 2: Find and kill processes**

```bash
# Find training process
ps aux | grep "[p]ython.*train.py"

# Kill it
kill <PID>

# Find dashboard process
ps aux | grep "[d]ashboard"

# Kill it
kill <PID>
```

**Method 3: Kill all related processes**

```bash
pkill -f "train.py"
pkill -f "live_monitor"
```

---

## Configuration Details

### Model Architecture

```
Layers:              6
Embedding dimension: 256
Attention heads:     4
Neurons per head:    8,192
MLP multiplier:      128
Vocabulary:          256 (byte-level)
Parameters:          ~25.3M

Layer 0 constraint:  ENABLED (center 256 neurons only)
```

### Training Hyperparameters

```
Max iterations:      100,000
Batch size:          8 (reduced from 32 to fit GPU)
Learning rate:       3e-4
Optimizer:           AdamW (β1=0.9, β2=0.95, weight_decay=0.1)
Checkpoint interval: 5,000 iterations
Print interval:      100 iterations
Device:              CUDA (GPU 0)
```

### Dataset Properties

```
Source:              PostgreSQL (bdh_phase3_pretraining)
Total iterations:    10,000
Sequence length:     256 bytes
Corpus size:         27 MB (72 documents)
Cache:               In-memory (all 10k iterations loaded)
Shuffle:             True (per epoch)
```

### Biomimetic Arithmetic Primitive

Each iteration includes an arithmetic operation:

- **Operation cycling**: × → - → + → ÷ (repeats every 4 iterations)
- **Tracked character**: Rotates through common English letters (e, t, a, o, i, n...)
- **Persistent count N**: Carries across iterations
- **Edge cases handled**: Division by zero → use 1, overflow → cap at 10,000

---

## Troubleshooting

### Problem: "CUDA out of memory"

**Cause**: Batch size too large for GPU memory

**Solution**: Reduce batch size in `launch_training.sh`:

```bash
# Edit launch_training.sh
BATCH_SIZE=8  # Try 4 if still OOM, or increase to 16 if GPU has more memory
```

Then restart:

```bash
kill <training_PID>
./launch_training.sh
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

### Problem: "Port 8050 already in use"

**Cause**: Dashboard already running or port occupied

**Solution 1**: Kill existing dashboard

```bash
lsof -ti:8050 | xargs kill
```

**Solution 2**: Use different port

```bash
# Edit launch_training.sh
PORT=8049  # Or 8051, 8052, etc.
```

### Problem: "Training very slow (CPU only)"

**Cause**: CUDA not available or not using GPU

**Check**:

```bash
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

If False, check:

1. NVIDIA drivers installed: `nvidia-smi`
2. CUDA toolkit installed: `nvcc --version`
3. PyTorch compiled with CUDA: `pip show torch`

### Problem: "Dashboard shows no data"

**Cause**: Metrics file not created yet or wrong path

**Solution**:

```bash
# Wait 60 seconds after training starts
# Then check metrics file exists
ls -l runs/run_*/metrics.jsonl

# If exists, restart dashboard
kill <dashboard_PID>
cd /home/todd/olympus/models/BDH
python -m src.utils.dashboard.live_monitor --auto --port 8050
```

### Problem: "Loss is NaN"

**Cause**: Learning rate too high or gradient explosion

**Solution**:

```bash
# Stop training
kill <training_PID>

# Edit launch_training.sh
LR=0.0001  # Reduce from 0.0003

# Restart
./launch_training.sh
```

---

## Advanced Usage

### Manual Training Launch (without dashboard)

```bash
cd /home/todd/olympus/models/BDH/experiments/phase3_hierarchical_curriculum
source ../../venv/bin/activate

python train.py \
    --max-iters 100000 \
    --batch-size 8 \
    --lr 3e-4 \
    --checkpoint-interval 5000 \
    --print-interval 100 \
    --clean-start
```

### Start Dashboard Separately

```bash
cd /home/todd/olympus/models/BDH
source venv/bin/activate
python -m src.utils.dashboard.live_monitor --auto --port 8050 --host "0.0.0.0"
```

### Resume from Checkpoint

```bash
# TODO: Not yet implemented in train.py
# Will need to add --resume flag and checkpoint loading logic
```

### Change Layer 0 Constraint

Edit `bdh.py` or create custom config:

```python
config = BDHConfig(
    n_layer=6,
    n_embd=256,
    n_head=4,
    layer0_constraint_enabled=False,  # DISABLE constraint
    # ... other params
)
```

### Run with Different Dataset Size

```bash
# Populate fewer iterations (faster testing)
python populate_database.py --max-iters 1000

# Or more iterations (longer training)
python populate_database.py --max-iters 50000
```

---

## Expected Timeline

**With GPU (RTX A6000, batch size 8):**

- ~350 iterations/minute
- 100,000 iterations = ~4.8 hours
- With checkpoints + overhead = **~6-8 hours total**

**Milestones:**

- 5,000 iterations: First checkpoint (~50 minutes)
- 10,000 iterations: Second checkpoint (~1.7 hours)
- 50,000 iterations: Grokking may begin (~8.5 hours)
- 100,000 iterations: Training complete (~17 hours)

**Loss trajectory (typical):**

- Iteration 100: ~1.5-2.0
- Iteration 1,000: ~0.5-0.8
- Iteration 10,000: ~0.3-0.5
- Iteration 100,000: ~0.1-0.3

---

## Files and Directories

```
phase3_hierarchical_curriculum/
├── ALBERTO.md                      ← This file
├── README.md                       ← Experiment design
├── PHASE3_BUILD_COMPLETE.md        ← Build summary
├── POSTGRES_COMPLETE.md            ← Database details
├── LAYER0_CONSTRAINT_IMPLEMENTATION.md ← Constraint details
│
├── train.py                        ← Main training script
├── phase3_dataset.py               ← Dataset loader
├── launch_training.sh              ← Launch script
├── training.log                    ← Training output log
├── dashboard.log                   ← Dashboard output log
│
├── init_database.py                ← Database initialization
├── populate_database.py            ← Database population
├── schema.sql                      ← PostgreSQL schema
│
├── data/                           ← Corpus files (72 documents)
├── components/                     ← Iteration constructor (8 components)
├── primitives/                     ← Data structures (9 primitives)
│
└── runs/                           ← Training runs
    └── run_20251104_HHMMSS/
        ├── README.md               ← Auto-generated run docs
        ├── config.json             ← Model config + hyperparams
        ├── metrics.jsonl           ← Training metrics
        └── checkpoints/
            ├── checkpoint_iter_5000.pt
            ├── checkpoint_iter_10000.pt
            └── checkpoint_latest.pt
```

---

## Key Commands Reference

```bash
# Navigate to experiment
cd /home/todd/olympus/models/BDH/experiments/phase3_hierarchical_curriculum

# Activate environment
source ../../venv/bin/activate

# Launch training + dashboard
./launch_training.sh

# Monitor training log
tail -f training.log

# Monitor GPU
watch -n 2 nvidia-smi

# Check database
psql -U todd -d bdh_phase3_pretraining -c "SELECT COUNT(*) FROM iterations;"

# Stop training
kill <training_PID>

# Stop dashboard
kill <dashboard_PID>

# Start unified dashboard
cd /home/todd/olympus/models/BDH
python -m src.utils.dashboard.app --port 8080
```

---

## Contact

For questions or issues, see:

- Training pipeline architecture: `/home/todd/olympus/models/BDH/TRAINING_PIPELINE_ARCHITECTURE.md`
- BDH model documentation: `/home/todd/olympus/models/BDH/README.md`
- Dashboard documentation: `/home/todd/olympus/models/BDH/src/utils/dashboard/UNIFIED_DASHBOARD_README.md`

---

**Document created**: 2025-11-04
**Current run**: `runs/run_20251104_121714`
**Training started**: 2025-11-04 12:17:14
**Expected completion**: 2025-11-04 19:00 (~6-8 hours)
