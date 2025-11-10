# BDH Dashboard v2.0 - Clean BDH-Native Implementation

**Created**: 2025-11-09
**Status**: Production-ready

## What's Different from v1?

### Built From Scratch with Correct BDH Concepts

**v1 (Legacy - now in `dashboard_legacy/`)**:
- ❌ 5000+ lines of code with Transformer assumptions
- ❌ "Layer 0", "Layer 1", "Layer N" terminology everywhere
- ❌ Block size called "context window"
- ❌ Attention heads treated as "parallel specialists"
- ❌ No Hebbian learning visualization
- ❌ Pedagogical experiment metrics (cross-modal, grokking, etc.)

**v2 (This Dashboard)**:
- ✅ Clean, minimal implementation (~600 lines total)
- ✅ "Iteration 0", "Iteration N" (shared parameters applied repeatedly)
- ✅ Block size correctly described as "training batch size"
- ✅ Hebbian learning metrics (encoder/decoder norms)
- ✅ Only core BDH metrics (loss, accuracy, gradient, GPU)
- ✅ No legacy Transformer concepts

## Architecture

### Core Files

```
dashboard_v2/
├── app.py                 # Main entry point (80 lines)
├── pages/
│   ├── home.py           # Experiment gallery (240 lines)
│   └── experiment.py     # Experiment detail (350 lines)
└── README.md             # This file
```

**Total**: ~670 lines vs 5000+ in legacy dashboard

### Pages

#### 1. Home (Experiment Gallery)

**URL**: `http://localhost:8081/`

**Features**:
- Auto-discovers all experiments in `experiments/` directory
- Shows model architecture: "N iterations × D × heads"
- Recent activity sorting
- Run counts and last modified timestamps
- Clean card-based UI

**Auto-refresh**: Every 30 seconds

#### 2. Experiment Detail

**URL**: `http://localhost:8081/experiment?path=/path/to/experiment`

**Tabs**:
1. **Training Metrics** (live):
   - Loss curve
   - Accuracy over time
   - Hebbian learning (encoder/decoder norms)
   - Gradient norm (stability)
   - GPU utilization and memory

2. **README**: Experiment documentation (markdown rendered)

3. **Config**: Experiment configuration (JSON formatted)

**Auto-refresh**: Metrics every 10 seconds

## BDH-Specific Terminology

### What We Say (Correct)

- **"Iteration 0"**: First pass through shared encoder
- **"Iteration 11"**: 12th pass through SAME encoder
- **"Block size"**: Training batch size (256 chars per gradient update)
- **"Hebbian norms"**: Synaptic strength (encoder/decoder parameter magnitudes)
- **"Shared parameters"**: All iterations use same encoder/decoder weights

### What We DON'T Say (Wrong - Transformer concepts)

- ~~"Layer 0"~~ (implies separate parameters)
- ~~"Context window"~~ (BDH has unlimited sequence length)
- ~~"Attention head specialization"~~ (heads are dimensional partitions)
- ~~"Per-layer metrics"~~ (no separate layers in BDH)

## Usage

### Launch Dashboard

```bash
cd /home/todd/olympus/models/BDH
source venv/bin/activate
python -m src.utils.dashboard_v2.app --port 8081
```

**Access**: http://localhost:8081

### Options

```bash
python -m src.utils.dashboard_v2.app --help

Options:
  --port PORT    Port to run on (default: 8080)
  --host HOST    Host to bind to (default: 0.0.0.0)
```

### Background Launch

```bash
# Launch in background
nohup python -m src.utils.dashboard_v2.app --port 8081 > dashboard.log 2>&1 &

# Check it's running
curl http://localhost:8081

# View logs
tail -f dashboard.log

# Stop
pkill -f "dashboard_v2.app"
```

## Metrics Displayed

### Core Training Metrics

1. **Loss**: Training loss over iterations
2. **Accuracy**: Training accuracy (%) over iterations
3. **Perplexity**: Calculated from loss

### BDH-Specific Metrics

4. **Hebbian Learning**:
   - Encoder norm (synaptic strength of shared encoder)
   - Decoder norm (synaptic strength of shared decoder)
   - These norms increase as connections strengthen through `xy_sparse = x_sparse * y_sparse`

5. **Gradient Norm**: Training stability indicator

6. **System Resources**:
   - GPU utilization (%)
   - GPU memory usage (MB)

### What's NOT Included (By Design)

- ❌ Per-layer activations (BDH has no separate layers)
- ❌ Cross-modal alignment (pedagogical experiment only)
- ❌ Grokking detection (specific experiment only)
- ❌ Level progression (pedagogical experiment only)

These were specific to certain experiments and don't represent core BDH metrics.

## Data Format

### Metrics File: `metrics.jsonl`

**Required fields**:
```json
{
  "iteration": 1000,
  "timestamp": 1762672152.5,
  "train_loss": 3.0325,
  "train_accuracy": 33.59,
  "perplexity": 20.75,
  "gradient_norm": 5.834,
  "encoder_norm": 233.99,
  "decoder_norm": 233.00
}
```

**Optional fields**:
```json
{
  "gpu_util": 95.2,
  "gpu_mem_used": 15234,
  "elapsed_sec": 802.95,
  "iter_time_ms": 804.54
}
```

### Config File: `config.json`

**Required structure**:
```json
{
  "experiment": "BDH_Philosophy_Conversational_POC",
  "model": {
    "n_layer": 12,
    "n_embd": 1024,
    "n_head": 8,
    "vocab_size": 256
  },
  "batch_size": 1,
  "block_size": 256,
  "learning_rate": 1e-4,
  "max_iters": 58593
}
```

### Directory Structure

```
experiments/
└── EXPERIMENT_NAME/
    ├── README.md              # Experiment documentation
    ├── code/                  # Training scripts
    ├── data/                  # Datasets
    └── runs/
        └── TIMESTAMP/
            ├── metrics.jsonl  # Training metrics (append-only)
            ├── config.json    # Experiment config
            ├── README.md      # Auto-generated run summary
            └── checkpoints/   # Model checkpoints
```

## Development

### Adding New Metrics

1. **Update training script** to log new metric in `metrics.jsonl`:
```python
with open(metrics_file, 'a') as f:
    json.dump({
        'iteration': iteration,
        # ... existing metrics ...
        'new_metric': value
    }, f)
    f.write('\n')
```

2. **Add chart function** in `pages/experiment.py`:
```python
def create_new_metric_chart(metrics):
    """New metric visualization"""
    iterations = [m['iteration'] for m in metrics]
    new_metric = [m.get('new_metric', 0) for m in metrics]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=iterations,
        y=new_metric,
        mode='lines',
        name='New Metric'
    ))

    fig.update_layout(
        title="New Metric Over Time",
        xaxis_title="Iteration",
        yaxis_title="Value",
        template="plotly_white"
    )

    return fig
```

3. **Add to layout** in `update_tab()` function:
```python
dbc.Row([
    dbc.Col([dcc.Graph(figure=create_new_metric_chart(metrics))], md=12),
])
```

### Adding New Pages

1. Create `pages/new_page.py`:
```python
import dash
from dash import html

dash.register_page(__name__, path='/new-page', name='New Page')

layout = html.Div([
    html.H1("New Page"),
    # Your content here
])
```

2. Dashboard auto-discovers and registers the page

3. Add navigation link if needed in `app.py`

## References

- **BDH Architecture**: `../../TRANSFORMER_VS_BDH.md`
- **Training Pipeline**: `../../TRAINING_PIPELINE_ARCHITECTURE.md`
- **Legacy Dashboard**: `../dashboard_legacy/` (for reference only)

## Changelog

### v2.0.0 (2025-11-09)

**Complete rewrite from scratch**:
- ✅ Removed all Transformer terminology
- ✅ Clean, minimal codebase (670 lines vs 5000+)
- ✅ BDH-native metrics and visualizations
- ✅ Correct architectural concepts throughout
- ✅ No legacy assumptions carried over

### v1.x (Archived - see `dashboard_legacy/`)

- Legacy implementation with Transformer assumptions
- Preserved for reference only
- Do not use for new experiments
