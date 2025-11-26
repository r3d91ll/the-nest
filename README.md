# The Nest

A unified ML experimentation platform for training, monitoring, and comparing neural network architectures.

## Overview

The Nest provides:
- **Multiple Model Architectures**: BDH (Hebbian learning), Titans (test-time memorization), and more
- **Unified Dashboard**: Real-time training monitoring, experiment gallery, model inference
- **Shared Infrastructure**: Checkpointing, metrics, convergence detection, data preparation
- **Experiment Management**: Organized experiments with automatic tracking

## Directory Structure

```
the-nest/
├── models/                    # Model architectures
│   ├── bdh/                   # BDH - Hebbian learning architecture
│   │   ├── model.py           # Core BDH model
│   │   ├── bdh_instrumented.py
│   │   └── bdh_metrics.py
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
├── experiments/               # Training experiments (gitignored)
│   └── {experiment_name}/
│       ├── README.md
│       ├── config.yaml
│       ├── code/
│       └── runs/
│
├── training-datasets/         # Training data (gitignored)
│
└── docs/                      # Documentation
    └── architecture/
```

## Quick Start

### Launch Dashboard
```bash
cd the-nest
source venv/bin/activate
python -m dashboard.app --port 8080
```

Access at: http://localhost:8080

### Run Training
```bash
cd experiments/{experiment_name}
python code/train.py --config config.yaml
```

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
