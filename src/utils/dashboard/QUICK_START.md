# BDH Dashboard - Quick Start Guide

## Launch Dashboard

```bash
cd /home/todd/olympus/models/BDH/dashboard
python live_monitor.py
```

That's it! The dashboard will:
1. Auto-discover all experiments with README.md files
2. Start web server on http://localhost:8050
3. Show dropdown selector at the top of the page

## Change Port

```bash
python live_monitor.py --port 8051
```

## View Dashboard

Open browser to: **http://localhost:8050**

## Using the Dashboard

### 1. Select Experiment
- Use the dropdown at the top to select which experiment to view
- 📊 = Has training data (metrics.jsonl)
- 📝 = README only (no metrics yet)

### 2. View README
- Click the "📝 README" tab (first tab)
- Always available for all experiments

### 3. View Training Metrics (if available)
- Click "📊 Training Metrics" tab
- Shows: Loss curve, cross-modal alignment, GPU/CPU usage, level progression
- Auto-refreshes every 5 seconds

### 4. Explore 3D Visualizations (if checkpoint exists)
- **🧊 3D Architecture**: Interactive model structure
- **⚡ Live Activations**: Type text to see layer activations
- **🔀 Attention Flow**: Select layer to see attention patterns
- **🔬 Neuron Details**: Explore individual neurons by layer

## What If No Metrics?

If an experiment hasn't started training yet:
- README tab works normally
- Metrics tab shows "No Training Data Yet" message
- 3D tabs show "Loading..." or "No checkpoint available"
- Everything works - no errors!

## Switch Experiments

Just select a different experiment from the dropdown - no need to restart!

## Discovered Experiments

On my system, dashboard finds:
- 11 experiments total
- 1 with training data
- 10 with README only

Examples:
- Liberal Education Curriculum
- Phase 2: Grokking Study
- Shakespeare Baseline
- ARC Training
- GSM8K Training
- etc.

## Troubleshooting

### Dashboard won't start
- Check Python dependencies installed
- Verify you're in `/home/todd/olympus/models/BDH/dashboard` directory
- Try: `pip install dash dash-bootstrap-components plotly`

### No experiments shown
- Verify experiments have README.md files
- Check `/home/todd/olympus/models/BDH/experiments/` exists

### Metrics not updating
- Check that training script is running
- Verify metrics.jsonl is being written
- Dashboard refreshes every 5 seconds

## File Locations

```
/home/todd/olympus/models/BDH/
├── dashboard/
│   ├── live_monitor.py          ← Main dashboard
│   ├── components/
│   │   ├── live_metrics.py      ← Metrics visualization
│   │   └── live_viz_3d.py       ← 3D visualizations
│   ├── QUICK_START.md           ← This file
│   ├── UPGRADE_NOTES.md         ← What changed
│   └── ARCHITECTURE_CHANGES.md  ← Technical details
│
└── experiments/
    ├── phase1_text_enrichment/
    │   ├── README.md            ← Auto-discovered
    │   ├── metrics.jsonl        ← Training data
    │   └── checkpoint_*.pt      ← Model checkpoints
    ├── phase2_grokking_study/
    │   └── README.md            ← Auto-discovered
    └── shakespeare_baseline/
        └── README.md            ← Auto-discovered
```

## Tips

1. **Leave dashboard running**: Switch experiments via dropdown instead of restarting
2. **README first**: Check README tab to understand experiment before viewing metrics
3. **Watch training**: Metrics tab auto-refreshes so you can watch training in real-time
4. **Explore visualizations**: 3D tabs are interactive - click, drag, zoom!
5. **Compare experiments**: Open dashboard, select experiment, take screenshot, select another

## Next Steps

- View `/home/todd/olympus/models/BDH/dashboard/README.md` for component details
- View `/home/todd/olympus/models/BDH/dashboard/UPGRADE_NOTES.md` for what changed
- View `/home/todd/olympus/models/BDH/dashboard/ARCHITECTURE_CHANGES.md` for technical details
