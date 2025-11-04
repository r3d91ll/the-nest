# BDH Unified Training Dashboard

**Single web application serving as the central interface for the entire BDH training pipeline.**

## Status: Phase 1 Complete ✅

The foundation of the unified dashboard is now operational with:
- ✅ Multi-page application architecture (Dash pages)
- ✅ Experiment gallery landing page (grid layout)
- ✅ Experiment detail pages (3-tab view)
- ✅ Navigation bar with links to all sections
- ✅ Auto-discovery of experiments and runs
- ✅ Real-time status monitoring
- ⚠️ Placeholder pages for Datasets, Pedagogies, Models, Create

## Quick Start

```bash
# From BDH root directory
cd /home/todd/olympus/models/BDH

# Activate environment
source venv/bin/activate

# Launch unified dashboard
python -m src.utils.dashboard.app --port 8080

# Or run in background
nohup python -u -m src.utils.dashboard.app --port 8080 > /tmp/unified_dashboard.log 2>&1 &
```

Access at: **http://localhost:8080**

## Architecture

```
src/utils/dashboard/
├── app.py                          # Main entry point with navigation
├── pages/
│   ├── home.py                     # ✅ Experiment gallery (grid)
│   ├── experiment_detail.py        # ✅ 3-tab experiment view
│   ├── datasets.py                 # ⚠️ Placeholder
│   ├── pedagogies.py               # ⚠️ Placeholder
│   ├── models.py                   # ⚠️ Placeholder
│   └── create.py                   # ⚠️ Placeholder
└── components/
    ├── experiment_card.py          # Experiment cards
    ├── grokking_metrics.py         # Grokking visualizations
    ├── live_metrics.py             # Live training metrics
    ├── live_viz_3d.py              # 3D neuron visualizations
    └── layer_viz.py                # Layer-wise analysis
```

## Features

### 1. Home Page - Experiment Gallery

**URL:** `http://localhost:8080/`

- **Grid layout** showing all experiments as cards
- **Status indicators:**
  - 🟢 RUNNING (metrics updated < 5 min ago)
  - ⚪ COMPLETED (has runs but not active)
  - 🔵 DESIGN_ONLY (README but no runs)
- **Search box** to filter experiments
- **Auto-refresh** every 10 seconds
- **"View Details"** button links to experiment detail page

### 2. Experiment Detail Page

**URL:** `http://localhost:8080/experiment/{experiment_name}`

**3-Tab Interface:**

#### Tab 1: 📄 Documentation
- Renders experiment's `README.md` with Markdown formatting
- Shows hypothesis, methodology, expected outcomes
- Falls back to "No documentation" if README missing

#### Tab 2: 📊 Live Monitor
- Real-time metrics if training active (auto-refresh every 5 sec)
- Historical metrics if training completed
- Shows:
  - Current iteration count
  - Training status
  - Loss curves (coming soon: full integration)
  - Layer-wise statistics (coming soon)

#### Tab 3: 🏷️ Model Card
- **Architecture:** Layers, embedding dim, attention heads, vocab size, parameter count
- **Training Config:** Max iterations, batch size, learning rate, device
- **Datasets:** List of datasets used (coming soon: full details)
- **Checkpoints:** Available checkpoints (coming soon: download links)

### 3. Navigation Bar

Always visible at top with links to:
- **Experiments** (home)
- **Datasets** (placeholder)
- **Pedagogies** (placeholder)
- **Models** (placeholder)
- **Create** (placeholder)

## Experiment Discovery

The dashboard automatically discovers experiments using this pattern:

```
experiments/
├── phase1_unified_convergence/     # Experiment directory
│   ├── README.md                   # Documentation (required)
│   └── runs/
│       ├── convergence_20251102_193943/
│       │   ├── metrics.jsonl       # Training metrics
│       │   ├── config.json         # Model config
│       │   └── checkpoints/
│       └── convergence_20251103_125250/
│           └── ...
└── phase2_grokking_study/
    ├── README.md
    └── runs/
        └── grokking_20251102_160046/
            └── ...
```

**Requirements for discovery:**
- Experiment must be in `experiments/` directory
- `README.md` at experiment root (for documentation)
- `runs/` subdirectory (for training data)
- `metrics.jsonl` in run directory (for status detection)

## Status Detection

**RUNNING:** `metrics.jsonl` modified within last 5 minutes
**COMPLETED:** Has runs but metrics not recently updated
**DESIGN_ONLY:** Has `README.md` but no runs yet

## Integration with Existing Code

The unified dashboard **coexists** with existing dashboards:

| Dashboard | Port | Purpose | Status |
|-----------|------|---------|--------|
| **Unified Dashboard** | 8080 | Central interface for all experiments | ✅ Active |
| Live Monitor (Phase 2) | 8050 | Single-experiment deep monitoring | ✅ Active |
| Live Monitor (Phase 1) | 8052 | Single-experiment deep monitoring | ✅ Active |
| Gallery (old) | 8051 | Dropdown-based gallery | ⚠️ Deprecated |

**Migration Path:**
- Phase 1 (Current): Unified dashboard provides high-level navigation
- Phase 2 (Next): Integrate live monitoring components into experiment detail page
- Phase 3: Deprecate standalone `live_monitor.py` in favor of unified app
- Phase 4: Add experiment creation wizard
- Phase 5: Add dataset/pedagogy management

## Roadmap

### Phase 1: Foundation ✅ COMPLETE
- [x] Multi-page app structure
- [x] Experiment gallery (home page)
- [x] Experiment detail pages (3 tabs)
- [x] Navigation bar
- [x] Auto-discovery and status detection

### Phase 2: Integration (Next)
- [ ] Embed live monitoring charts into experiment detail page
- [ ] Full metrics visualization (loss, convergence, layer stats)
- [ ] Integrate grokking metrics component
- [ ] Integrate 3D neuron visualization
- [ ] Checkpoint management (list, download, compare)

### Phase 3: Advanced Features
- [ ] Datasets page (browse, create, modify)
- [ ] Pedagogies page (configure curriculum strategies)
- [ ] Models page (model gallery with lineage)
- [ ] Experiment creation wizard (5-step process)

### Phase 4: Polish
- [ ] User authentication (if needed)
- [ ] Experiment annotations and notes
- [ ] Export results as reports
- [ ] Dashboard customization (themes, layouts)

## Development

### Adding a New Page

1. Create `pages/my_new_page.py`:

```python
import dash
from dash import html

dash.register_page(__name__, path='/my-page', title='My Page')

def layout():
    return html.Div([
        html.H2("My New Page"),
        # Your content here
    ])
```

2. Add link to navigation bar in `app.py`
3. Page automatically available at `/my-page`

### Adding a New Component

1. Create `components/my_component.py`
2. Import in relevant page file
3. Use component in page layout

### Testing

```bash
# Test launch (exits after 10 sec)
timeout 10 python -m src.utils.dashboard.app --port 8081

# Launch with debug mode
python -m src.utils.dashboard.app --port 8081 --debug
```

## Related Documentation

- **Architecture:** `EXPERIMENT_DASHBOARD_ARCHITECTURE.md` - Complete vision and design
- **Grokking Metrics:** `GROKKING_DASHBOARD_PLAN.md` - Grokking detection dashboard
- **Training Pipeline:** `/home/todd/olympus/models/BDH/TRAINING_PIPELINE_ARCHITECTURE.md`
- **Experiment Setup:** `/home/todd/olympus/models/BDH/EXPERIMENT_SETUP_GUIDE.md`

## Troubleshooting

### Dashboard won't start

```bash
# Check if port is already in use
lsof -i :8080

# Kill existing process
kill $(lsof -t -i:8080)

# Check logs
tail -50 /tmp/unified_dashboard.log
```

### Experiments not showing up

- Verify `experiments/` directory exists at BDH root
- Check experiment has `README.md` or `runs/` subdirectory
- Refresh page or wait for auto-refresh (10 sec)

### Status shows wrong state

- Status based on `metrics.jsonl` modification time
- Active = modified within last 5 minutes
- Adjust threshold in `pages/home.py` if needed

## Support

For issues, see:
- Architecture document: `EXPERIMENT_DASHBOARD_ARCHITECTURE.md`
- Component documentation: `components/README.md` (coming soon)
- Training pipeline docs: `TRAINING_PIPELINE_ARCHITECTURE.md`
