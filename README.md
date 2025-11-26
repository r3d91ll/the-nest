# The Nest

A unified ML experimentation platform for training, monitoring, and comparing neural network architectures.

## Overview

The Nest provides:
- **Multiple Model Architectures**: BDH (Hebbian learning), Titans (test-time memorization), and more
- **Unified Dashboard**: Real-time training monitoring, experiment gallery, model inference
- **Shared Infrastructure**: Checkpointing, metrics, convergence detection, data preparation
- **Experiment Management**: Organized experiments with automatic tracking

## Directory Structure

```text
the-nest/
├── models/                    # Model architectures
│   ├── bdh/                   # BDH - Hebbian learning architecture
│   │   ├── model.py           # Core BDH model (BDH, BDHConfig)
│   │   └── README.md          # Architecture documentation
│   └── titans/                # Titans - Test-time memorization (coming soon)
│
├── dashboard/                 # The Nest monitoring UI
│   ├── app.py                 # Main dashboard application
│   ├── config.yaml            # GPU/tokenizer configuration
│   └── pages/
│       ├── home.py            # Experiment gallery
│       ├── experiment.py      # Live training monitor
│       ├── evaluation.py      # Model inference
│       └── monitoring.py      # System monitoring
│
├── infrastructure/            # Shared training infrastructure
│   ├── training/              # Checkpointing, convergence, metrics
│   ├── data_prep/             # Dataset preparation utilities
│   ├── analysis/              # Analysis tools
│   └── utils/                 # Experiment utilities, reporting
│
├── experiments/               # Training experiments
│   ├── bdh_classic_10m/       # Reference: Byte-level BDH (~10M params)
│   ├── bdh_tokenized_10m/     # Reference: BPE tokenized BDH (~10M params)
│   └── {your_experiment}/
│       ├── README.md
│       ├── code/
│       └── runs/
│
├── training-datasets/         # Training data (gitignored)
│
└── docs/                      # Documentation
    └── architecture/
```

## Quick Start

### Installation
```bash
git clone https://github.com/r3d91ll/the-nest.git
cd the-nest
python -m venv venv
source venv/bin/activate
pip install torch numpy matplotlib dash dash-bootstrap-components plotly psutil requests pyyaml
```

### Run Reference Experiments
```bash
# Classic BDH (byte-level, ~10M params)
python experiments/bdh_classic_10m/code/train.py

# Or tokenized BDH (BPE, ~10M params)
python experiments/bdh_tokenized_10m/code/train.py
```

### Launch Dashboard
```bash
python -m dashboard.app --port 8080
```

Access at: [http://localhost:8080](http://localhost:8080)

## Model Architectures

### BDH (Baby Dragon Hatchling)
Post-transformer architecture with Hebbian learning for investigating layer specialization.
- Shared encoder/decoder with iterative refinement
- Hebbian synaptic strengthening
- Sparse activation via ReLU gating
- See: `models/bdh/`

### Titans (Coming Soon)
Test-time memorization architecture from "Titans: Learning to Memorize at Test Time"
- Neural memory modules with gradient-based optimization
- Surprise metric for memory importance
- MAC, MAG, MAL variants
- See: `models/titans/`

## Dashboard Features

- **Experiment Gallery**: Browse all experiments with status indicators
- **Live Monitoring**: Real-time loss curves, GPU usage, Hebbian metrics
- **Model Inference**: Test trained models interactively
- **Report Generation**: PDF status reports with metrics and charts

## License

MIT License - see LICENSE.md
