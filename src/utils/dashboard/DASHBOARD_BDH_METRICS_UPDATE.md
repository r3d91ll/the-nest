# Dashboard BDH Metrics Update

**Date**: 2025-11-07
**Purpose**: Add comprehensive BDH-specific metrics visualization to unified dashboard

---

## Summary

Updated the unified dashboard (`app.py`) to support all BDH-specific metrics tracked by experiments, including Hebbian sparsity, D_eff ratio, beta collapse, and layer-wise activations.

---

## Changes Made

### 1. New Chart Functions (`components/live_metrics.py`)

Added three new chart creation functions:

#### A. `create_bdh_metrics_chart(all_metrics)`
**Purpose**: Display core BDH metrics (Hebbian sparsity, D_eff, beta collapse)

**Features**:
- 3-row subplot layout
- Row 1: Hebbian Sparsity %
  - Target range: 4-5% (green zone)
  - Tracks: `hebbian_sparsity_pct`
- Row 2: D_eff Ratio %
  - Minimum: 8% (red line)
  - Ideal: 30% (green line)
  - Tracks: `D_eff_ratio` (converted to %)
- Row 3: Beta Collapse
  - Warning: >2.0 (red line)
  - Safe zone: 0-2.0 (green zone)
  - Tracks: `beta_collapse`

**Metrics Expected**:
```json
{
  "hebbian_sparsity_pct": 4.5,
  "D_eff": 205,
  "D_eff_ratio": 0.80,
  "beta_collapse": 0.15
}
```

#### B. `create_layer_activations_chart(all_metrics, n_layers=12)`
**Purpose**: Visualize mean activation per layer over time

**Features**:
- Adapts to model size (6, 12, 16, 32 layers)
- 12 colors for layer traces
- Automatically detects layer count from config
- Tracks: `layer_0_activation` through `layer_{n-1}_activation`

**Metrics Expected**:
```json
{
  "layer_0_activation": 89.3,
  "layer_1_activation": 45.2,
  "layer_2_activation": 32.1,
  ...
  "layer_11_activation": 12.5,
  "dominant_layer": 0,
  "dominant_value": 89.3,
  "activation_spread": 76.8
}
```

**Key Insight**: Layer 0 dominance (hypothesis test for 256 primitives)

#### C. `create_phase_progression_chart(all_metrics)`
**Purpose**: Track curriculum phase transitions (for multi-phase experiments)

**Features**:
- Step chart showing phase switches
- Grid lines for each phase
- Tracks: `phase` field (1, 2, 3)

**Metrics Expected**:
```json
{
  "phase": 1  // or 2, or 3
}
```

---

### 2. Dashboard Integration (`pages/experiment_detail.py`)

#### A. Updated Imports
Added new functions to imports:
```python
from components.live_metrics import (
    ...,
    create_bdh_metrics_chart,
    create_layer_activations_chart,
    create_phase_progression_chart
)
```

#### B. New Tab: 🧬 BDH Metrics
Added between "Training Metrics" and "System Resources" tabs:

```python
dbc.Tab(
    html.Div([
        html.H5("BDH-Specific Metrics"),
        dcc.Graph(figure=create_bdh_metrics_chart(metrics_data)),

        html.H5("Layer Activations"),
        dcc.Graph(figure=create_layer_activations_chart(
            metrics_data,
            n_layers=config.get('model', {}).get('n_layer', 12)
        )),

        html.H5("Phase Progression"),
        dcc.Graph(figure=create_phase_progression_chart(metrics_data)),
    ]),
    label="🧬 BDH Metrics",
    tab_id="bdh-metrics"
)
```

**Tab Features**:
- Auto-detects layer count from `config.json`
- Gracefully handles missing metrics (shows "Waiting for data...")
- Real-time updates via Dash intervals

---

## Compatibility

### Works With All Experiments

**BDH_Paper_500M** (12 layers):
- ✅ All BDH metrics
- ✅ Layer activations (0-11)
- ✅ Phase progression (1→2→3)

**Phase2_Grokking_Study** (16 layers):
- ✅ All BDH metrics
- ✅ Layer activations (0-15)
- ✅ Curriculum level progression (existing charts)

**Other Experiments** (6 layers, etc.):
- ✅ Auto-adapts to layer count
- ✅ Gracefully handles missing BDH metrics

### Backward Compatibility
- Existing charts unchanged
- No breaking changes to existing experiments
- New charts only appear when metrics are available

---

## Metrics Format

### Required Fields in `metrics.jsonl`

**Core BDH Metrics** (logged every 100 iterations):
```json
{
  "iteration": 1000,
  "hebbian_sparsity_pct": 4.5,
  "D_eff": 205,
  "D_eff_ratio": 0.80,
  "beta_collapse": 0.15
}
```

**Layer Activations** (logged every 100 iterations):
```json
{
  "iteration": 1000,
  "layer_0_activation": 89.3,
  "layer_1_activation": 45.2,
  ...
  "layer_11_activation": 12.5,
  "dominant_layer": 0,
  "dominant_value": 89.3,
  "activation_spread": 76.8
}
```

**Phase Progression** (logged every iteration):
```json
{
  "iteration": 1000,
  "phase": 1  // Phase 1, 2, or 3
}
```

### Optional Fields
- `dominant_layer`: Highest-activation layer
- `dominant_value`: Max activation value
- `activation_spread`: Max - min activation across layers

---

## Target Ranges (Visual Indicators)

### Hebbian Sparsity
- **Target**: 4-5% (green zone)
- **Meaning**: Percentage of Hebbian co-activations that are non-zero
- **Concern**: <2% or >10% (too sparse or too dense)

### D_eff Ratio
- **Minimum**: >8% (red line)
- **Ideal**: >30% (green line)
- **Meaning**: Effective dimensionality as % of embedding dimension
- **Concern**: <8% indicates dimensional collapse

### Beta Collapse
- **Target**: <2.0 (green zone)
- **Warning**: >2.0 (red line)
- **Meaning**: Dimensional collapse indicator
- **Concern**: >2.5 indicates severe collapse

---

## Testing

### Manual Test
```bash
cd /home/todd/olympus/models/BDH
python3 -m src.utils.dashboard.app --port 8080
# Access: http://localhost:8080
# Navigate to any experiment with BDH metrics
# Click "🧬 BDH Metrics" tab
```

### Expected Behavior
1. **No Data Yet**: Shows "Waiting for BDH metrics..."
2. **Partial Data**: Shows available charts, hides missing ones
3. **Full Data**: Shows all three charts with target ranges

---

## File Changes

### Modified Files
1. `src/utils/dashboard/components/live_metrics.py`
   - Added: `create_bdh_metrics_chart()` (86 lines)
   - Added: `create_layer_activations_chart()` (55 lines)
   - Added: `create_phase_progression_chart()` (48 lines)

2. `src/utils/dashboard/pages/experiment_detail.py`
   - Added imports (3 new functions)
   - Added "🧬 BDH Metrics" tab (14 lines)

**Total Changes**: ~203 lines added (no deletions)

---

## Benefits

### For BDH_Paper_500M
- **Real-time hypothesis validation**: Watch Layer 0 activation for 256 primitives
- **Health monitoring**: Ensure Hebbian sparsity and D_eff stay in target ranges
- **Phase transition tracking**: Visualize curriculum phase switches

### For All BDH Experiments
- **Unified metrics**: Same dashboard for all experiments
- **Adaptive visualization**: Auto-detects model size and metrics
- **Historical comparison**: Compare layer specialization across experiments

### For Researchers
- **No manual analysis**: Metrics visible immediately during training
- **Target validation**: Clear visual indicators for success criteria
- **Multi-experiment**: Browse all experiments from single dashboard

---

## Future Enhancements

### Planned (Optional)
1. **Layer Heatmap**: 2D heatmap of layer activations over time
2. **Primitive Detection**: Highlight when ~256 neurons activate on Layer 0
3. **Phase Transition Alerts**: Notify when convergence detected
4. **Comparative View**: Side-by-side comparison of multiple runs
5. **Export**: Download BDH metrics as CSV for external analysis

---

## Usage Example

### Training Script (Already Implemented)
```python
# code/train.py
for iteration in range(max_iters):
    # ... training step ...

    if iteration % 100 == 0:  # BDH metrics every 100 iters
        xy_sparse = model.get_hebbian_activations(x)
        hebbian_sparsity = compute_hebbian_sparsity(xy_sparse)
        d_eff, d_eff_ratio, beta = compute_deff_and_beta(embeddings)
        layer_stats = compute_layer_activations(xy_sparse)

        metrics = {
            'iteration': iteration,
            'phase': current_phase,
            'hebbian_sparsity_pct': hebbian_sparsity,
            'D_eff': d_eff,
            'D_eff_ratio': d_eff_ratio,
            'beta_collapse': beta,
            **layer_stats  # layer_0_activation, ..., dominant_layer
        }

        json.dump(metrics, metrics_f)
```

### Dashboard Access
```bash
# Launch dashboard
python3 -m src.utils.dashboard.app --port 8080

# Access: http://localhost:8080
# Click: BDH_Paper_500M/runs/{timestamp}
# Tab: 🧬 BDH Metrics
```

---

## Success Criteria

### Dashboard is Ready When:
- [x] All three new charts render correctly
- [x] Target ranges displayed (green zones, red lines)
- [x] Layer count adapts to model size
- [x] Missing metrics handled gracefully
- [x] Real-time updates work
- [x] Backward compatible with existing experiments

---

**Status**: ✅ Complete (2025-11-07)
**Ready For**: BDH_Paper_500M training launch
