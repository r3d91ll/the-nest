# Grokking Metrics Dashboard Enhancement Plan

**Created**: 2025-11-02
**Purpose**: Add grokking detection visualization to live monitoring dashboard for Phase 2 experiment

---

## Overview

The Phase 2 Grokking Study requires real-time visualization of 5 grokking detection criteria. The dashboard must provide clear visual feedback when the model transitions from memorization to generalization.

**Key Requirement**: Display grokking score (X/5 criteria met) and alert when ≥3 criteria are satisfied.

---

## Grokking Detection Criteria

### 1. Generalization Gap Collapse
**Metric**: `val_loss - train_loss`
**Target**: < 0.05 (from initial >0.5)
**Status**: ✓ Met when gap < 0.05

**Visualization**:
- Real-time line plot showing:
  - Train loss (blue)
  - Val loss (orange)
  - Gap (red fill between lines)
- Horizontal threshold line at 0.05
- Color transition: Red → Yellow → Green as gap approaches 0.05
- Large "GAP COLLAPSED" banner when criterion met

### 2. Plateau → Drop Pattern
**Metric**: Val loss plateau detection followed by >30% sudden drop
**Detection Logic**:
```python
def detect_plateau_drop(val_loss_history, window=50):
    # Plateau: variance < threshold for `window` iterations
    recent = val_loss_history[-window:]
    is_plateau = np.std(recent) < 0.01

    # Drop: current < 0.7 * plateau_mean
    if is_plateau and len(val_loss_history) > window + 10:
        plateau_mean = np.mean(recent)
        current = val_loss_history[-1]
        drop_pct = (plateau_mean - current) / plateau_mean
        return drop_pct > 0.30
    return False
```

**Visualization**:
- Annotated time series plot
- Mark plateau regions with gray background
- Mark drop events with green arrow down
- Display drop percentage when detected

### 3. Sustained Improvement Trend
**Metric**: Continuing downward trend (not just noise)
**Detection Logic**:
```python
def detect_sustained_improvement(val_loss_history, window=100):
    if len(val_loss_history) < window:
        return False

    recent = val_loss_history[-window:]
    # Linear regression slope
    x = np.arange(len(recent))
    slope, _ = np.polyfit(x, recent, 1)

    # Negative slope AND R² > 0.5 (not noise)
    r_squared = calculate_r_squared(x, recent, slope)
    return slope < 0 and r_squared > 0.5
```

**Visualization**:
- Trend line overlay on val loss plot
- Display slope and R² values
- Green checkmark when sustained improvement detected
- Moving average (MA-100) for clarity

### 4. Cross-Modal Transfer Improvement
**Metric**: L3 metrics improving on validation set
**Detection Logic**:
```python
def detect_cross_modal_transfer(l3_metrics_history, threshold=0.15):
    # L3 metrics: modality-specific validation performance
    # Example: {'image': 0.85, 'audio': 0.82, 'text': 0.88}

    if len(l3_metrics_history) < 50:
        return False

    # Check improvement across ALL modalities
    for modality in ['image', 'audio', 'text']:
        early = np.mean([m[modality] for m in l3_metrics_history[:25]])
        late = np.mean([m[modality] for m in l3_metrics_history[-25:]])
        improvement = late - early
        if improvement < threshold:
            return False

    return True
```

**Visualization**:
- 3-line plot (image, audio, text L3 metrics)
- Show improvement percentage per modality
- Green checkmark when ALL modalities show improvement
- Heatmap: early (iterations 0-25) vs late (last 25 iterations)

### 5. Statistical Stability
**Metric**: Metrics stable over evaluation window (low variance)
**Detection Logic**:
```python
def detect_statistical_stability(val_loss_history, window=50, threshold=0.02):
    if len(val_loss_history) < window:
        return False

    recent = val_loss_history[-window:]
    variance = np.var(recent)
    mean = np.mean(recent)

    # Coefficient of variation < threshold
    cv = np.sqrt(variance) / mean
    return cv < threshold
```

**Visualization**:
- Rolling variance plot (window=50)
- Horizontal threshold line
- Color coding: Red (unstable) → Green (stable)
- Display current CV (coefficient of variation)

---

## Dashboard Layout

### New "Grokking Metrics" Tab

```
┌────────────────────────────────────────────────────────────┐
│ GROKKING SCORE: 3/5 ✓ GROKKING DETECTED!                  │
│ [████████████████████░░░░░░░░] 60% confidence              │
└────────────────────────────────────────────────────────────┘

┌─────────────────────┬─────────────────────┬────────────────┐
│ Criterion 1: ✓      │ Criterion 2: ✓      │ Criterion 3: ✓ │
│ Gap Collapse        │ Plateau→Drop        │ Sustained      │
│ [Gap: 0.03]         │ [Drop: 35%]         │ [Slope: -0.02] │
└─────────────────────┴─────────────────────┴────────────────┘

┌─────────────────────┬──────────────────────────────────────┐
│ Criterion 4: ✗      │ Criterion 5: ✗                       │
│ Cross-Modal         │ Statistical Stability                │
│ [2/3 modalities]    │ [CV: 0.05 > 0.02]                    │
└─────────────────────┴──────────────────────────────────────┘

┌────────────────────────────────────────────────────────────┐
│ Generalization Gap                                         │
│ [Line plot: train_loss, val_loss, gap with threshold]     │
└────────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────────────┐
│ Validation Loss Pattern                                    │
│ [Annotated plot with plateau/drop markers]                │
└────────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────────────┐
│ Cross-Modal L3 Metrics                                     │
│ [3-line plot: image, audio, text performance]             │
└────────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────────────┐
│ Statistical Stability                                      │
│ [Rolling variance plot with CV indicator]                 │
└────────────────────────────────────────────────────────────┘
```

---

## Implementation Plan

### Phase 1: Data Collection (in training script)

**File**: `experiments/phase2_grokking_study/code/train_grokking.py`

**Metrics to log**:
```python
# Every 100 iterations
metrics = {
    'iteration': iteration,
    'timestamp': time.time(),
    'train_loss': train_loss,
    'val_loss': val_loss,
    'generalization_gap': val_loss - train_loss,
    'l3_metrics': {
        'image_val_acc': image_val_acc,
        'audio_val_acc': audio_val_acc,
        'text_val_acc': text_val_acc
    },
    'curriculum_weights': current_weights,
    # Grokking detection
    'grokking_criteria': {
        'gap_collapsed': gap < 0.05,
        'plateau_drop_detected': detect_plateau_drop(val_loss_history),
        'sustained_improvement': detect_sustained_improvement(val_loss_history),
        'cross_modal_transfer': detect_cross_modal_transfer(l3_history),
        'statistical_stability': detect_statistical_stability(val_loss_history)
    },
    'grokking_score': sum(grokking_criteria.values())
}

# Append to metrics.jsonl
with open(metrics_file, 'a') as f:
    json.dump(metrics, f)
    f.write('\n')
```

### Phase 2: Dashboard Component

**New File**: `src/utils/dashboard/components/grokking_metrics.py`

```python
import plotly.graph_objs as go
from dash import dcc, html
import numpy as np

class GrokkingMetricsVisualizer:
    def __init__(self):
        self.gap_threshold = 0.05
        self.drop_threshold = 0.30
        self.stability_threshold = 0.02

    def create_grokking_score_banner(self, criteria, score):
        """Large banner showing X/5 criteria met."""
        is_grokking = score >= 3
        color = 'green' if is_grokking else 'orange' if score >= 2 else 'red'

        return html.Div([
            html.H2(
                f"GROKKING SCORE: {score}/5",
                style={'color': color, 'textAlign': 'center'}
            ),
            html.H3(
                "✓ GROKKING DETECTED!" if is_grokking else "Monitoring...",
                style={'color': color, 'textAlign': 'center'}
            ),
            html.Progress(
                value=score, max=5,
                style={'width': '100%', 'height': '30px'}
            )
        ])

    def create_gap_collapse_plot(self, iterations, train_loss, val_loss):
        """Plot showing generalization gap with threshold."""
        gap = [v - t for v, t in zip(val_loss, train_loss)]

        fig = go.Figure()

        # Train loss
        fig.add_trace(go.Scatter(
            x=iterations, y=train_loss,
            name='Train Loss',
            line=dict(color='blue')
        ))

        # Val loss
        fig.add_trace(go.Scatter(
            x=iterations, y=val_loss,
            name='Val Loss',
            line=dict(color='orange')
        ))

        # Gap (fill between)
        fig.add_trace(go.Scatter(
            x=iterations, y=gap,
            name='Generalization Gap',
            fill='tozeroy',
            line=dict(color='red'),
            yaxis='y2'
        ))

        # Threshold line
        fig.add_hline(
            y=self.gap_threshold,
            line_dash="dash",
            line_color="green",
            annotation_text="Target Gap < 0.05",
            yref='y2'
        )

        fig.update_layout(
            title="Generalization Gap Collapse",
            xaxis_title="Iteration",
            yaxis_title="Loss",
            yaxis2=dict(
                title="Gap",
                overlaying='y',
                side='right'
            )
        )

        return dcc.Graph(figure=fig)

    def create_plateau_drop_plot(self, iterations, val_loss, plateaus, drops):
        """Annotated plot showing plateau→drop patterns."""
        fig = go.Figure()

        # Val loss line
        fig.add_trace(go.Scatter(
            x=iterations, y=val_loss,
            name='Val Loss',
            line=dict(color='orange')
        ))

        # Mark plateaus (gray rectangles)
        for start, end in plateaus:
            fig.add_vrect(
                x0=start, x1=end,
                fillcolor="gray", opacity=0.2,
                annotation_text="Plateau",
                annotation_position="top left"
            )

        # Mark drops (green arrows)
        for iteration, drop_pct in drops:
            fig.add_annotation(
                x=iteration, y=val_loss[iteration],
                text=f"↓ {drop_pct:.1%}",
                showarrow=True,
                arrowhead=2,
                arrowcolor="green"
            )

        fig.update_layout(
            title="Plateau → Drop Detection",
            xaxis_title="Iteration",
            yaxis_title="Val Loss"
        )

        return dcc.Graph(figure=fig)

    def create_cross_modal_plot(self, iterations, l3_metrics):
        """3-line plot for image/audio/text L3 metrics."""
        fig = go.Figure()

        for modality, color in [('image', 'red'), ('audio', 'blue'), ('text', 'green')]:
            values = [m[modality] for m in l3_metrics]
            fig.add_trace(go.Scatter(
                x=iterations, y=values,
                name=f"{modality.capitalize()} Val Acc",
                line=dict(color=color)
            ))

        fig.update_layout(
            title="Cross-Modal Transfer (L3 Metrics)",
            xaxis_title="Iteration",
            yaxis_title="Validation Accuracy"
        )

        return dcc.Graph(figure=fig)

    def create_stability_plot(self, iterations, val_loss, window=50):
        """Rolling variance plot with CV indicator."""
        # Calculate rolling variance
        rolling_var = []
        rolling_cv = []

        for i in range(len(val_loss)):
            if i < window:
                rolling_var.append(None)
                rolling_cv.append(None)
            else:
                recent = val_loss[i-window:i]
                var = np.var(recent)
                mean = np.mean(recent)
                cv = np.sqrt(var) / mean if mean > 0 else 0
                rolling_var.append(var)
                rolling_cv.append(cv)

        fig = go.Figure()

        # Variance plot
        fig.add_trace(go.Scatter(
            x=iterations, y=rolling_cv,
            name='Coefficient of Variation',
            line=dict(color='purple')
        ))

        # Threshold
        fig.add_hline(
            y=self.stability_threshold,
            line_dash="dash",
            line_color="green",
            annotation_text="Stability Threshold (CV < 0.02)"
        )

        fig.update_layout(
            title="Statistical Stability (Rolling CV)",
            xaxis_title="Iteration",
            yaxis_title="Coefficient of Variation"
        )

        return dcc.Graph(figure=fig)
```

### Phase 3: Integration with Live Monitor

**File**: `src/utils/dashboard/live_monitor.py`

**Add new tab**:
```python
from components.grokking_metrics import GrokkingMetricsVisualizer

# In layout
tabs = dcc.Tabs([
    dcc.Tab(label='Training Metrics', value='tab-1'),
    dcc.Tab(label='3D Visualization', value='tab-2'),
    dcc.Tab(label='Grokking Metrics', value='tab-3'),  # NEW
], value='tab-1')

# Callback for grokking tab
@app.callback(
    Output('grokking-tab-content', 'children'),
    Input('interval', 'n_intervals')
)
def update_grokking_tab(n):
    # Load metrics from metrics.jsonl
    metrics = load_metrics()

    if 'grokking_criteria' not in metrics[-1]:
        return html.Div("No grokking metrics available (Phase 1 experiment)")

    # Extract data
    iterations = [m['iteration'] for m in metrics]
    train_loss = [m['train_loss'] for m in metrics]
    val_loss = [m['val_loss'] for m in metrics]
    l3_metrics = [m['l3_metrics'] for m in metrics]

    # Current grokking status
    latest = metrics[-1]
    criteria = latest['grokking_criteria']
    score = latest['grokking_score']

    # Create visualizations
    viz = GrokkingMetricsVisualizer()

    return html.Div([
        viz.create_grokking_score_banner(criteria, score),

        # Criteria status cards
        html.Div([
            create_criterion_card("Gap Collapse", criteria['gap_collapsed'], latest['generalization_gap']),
            create_criterion_card("Plateau→Drop", criteria['plateau_drop_detected']),
            create_criterion_card("Sustained", criteria['sustained_improvement']),
            create_criterion_card("Cross-Modal", criteria['cross_modal_transfer']),
            create_criterion_card("Stability", criteria['statistical_stability']),
        ], style={'display': 'flex', 'flexWrap': 'wrap'}),

        # Plots
        viz.create_gap_collapse_plot(iterations, train_loss, val_loss),
        viz.create_plateau_drop_plot(iterations, val_loss, detect_plateaus(val_loss), detect_drops(val_loss)),
        viz.create_cross_modal_plot(iterations, l3_metrics),
        viz.create_stability_plot(iterations, val_loss),
    ])
```

### Phase 4: Alert System

**Alert when grokking detected**:
```python
def check_grokking_alert(metrics):
    latest = metrics[-1]
    score = latest['grokking_score']

    # Check if just triggered (score went from 2 → 3)
    if len(metrics) > 1:
        prev_score = metrics[-2]['grokking_score']
        if prev_score < 3 and score >= 3:
            # Send alert (email, Slack, or desktop notification)
            send_alert(
                title="🎉 GROKKING DETECTED!",
                message=f"Score: {score}/5 at iteration {latest['iteration']}"
            )

            # Log to file
            with open('grokking_alerts.log', 'a') as f:
                f.write(f"{latest['timestamp']}: Grokking detected at iteration {latest['iteration']}\n")
```

---

## Files to Create/Modify

### New Files
1. **`src/utils/dashboard/components/grokking_metrics.py`**
   - GrokkingMetricsVisualizer class
   - All 5 criterion visualization methods

2. **`src/utils/dashboard/GROKKING_DASHBOARD_PLAN.md`** (this file)
   - Complete specification

### Modified Files
1. **`src/utils/dashboard/live_monitor.py`**
   - Add "Grokking Metrics" tab
   - Add callbacks for grokking visualizations
   - Add alert system

2. **`experiments/phase2_grokking_study/code/train_grokking.py`**
   - Add grokking detection logic
   - Log grokking criteria to metrics.jsonl

---

## Testing Plan

1. **Unit Tests**: Test each criterion detection function independently
2. **Integration Test**: Run dashboard with mock data showing grokking transition
3. **Live Test**: Launch Phase 2 experiment and verify real-time updates

---

## Timeline

- **Day 1**: Implement `GrokkingMetricsVisualizer` class
- **Day 2**: Integrate with `live_monitor.py`, add new tab
- **Day 3**: Implement grokking detection in training script
- **Day 4**: Testing and refinement
- **Day 5**: Documentation and launch

---

## Notes

1. **Backward Compatibility**: Phase 1 experiments won't have grokking metrics - show message "Not applicable for this experiment"

2. **Performance**: Grokking calculations (especially plateau detection) should be efficient - use numpy vectorization

3. **Configurability**: Make thresholds configurable via dashboard UI:
   - Gap threshold (default: 0.05)
   - Drop threshold (default: 0.30)
   - Stability threshold (default: 0.02)

4. **Export**: Add "Export Grokking Report" button to generate PDF summary when detected

---

**Next Steps**: Begin implementation with `grokking_metrics.py` component.
