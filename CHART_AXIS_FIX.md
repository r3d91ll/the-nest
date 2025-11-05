# Chart Axis Infinite Growth Fix

## Problem Description

Charts in the dashboard were experiencing infinite vertical growth when visible in the viewport. The y-axis would show thousands of tick marks, making the chart grow downward infinitely.

## Root Cause

The issue was **NOT** with axis swap (x/y were correct), but with:
1. Plotly's responsive sizing trying to resize continuously when chart is in viewport
2. Missing constraints on axis behavior and chart dimensions

## Solution

Apply ALL of the following fixes to prevent infinite growth:

### 1. Chart Layout Configuration

In the chart creation function (e.g., `create_loss_curve()`):

```python
fig.update_layout(
    title='Chart Title',
    xaxis_title='Iteration',
    yaxis_title='Value',
    hovermode='x unified',
    template='plotly_white',
    height=400,  # CRITICAL: Fixed height
    autosize=True,  # Allow horizontal sizing to container
    xaxis=dict(type='linear', fixedrange=True),  # CRITICAL: Lock x-axis
    yaxis=dict(type='linear', fixedrange=True),  # CRITICAL: Lock y-axis
    uirevision=False
)
```

**Key fixes:**
- `height=400` - Locks vertical size
- `fixedrange=True` - Prevents axis from resizing/zooming
- `autosize=True` - Allows horizontal responsiveness only
- Remove `nticks` limit (was causing issues)
- Remove explicit `width` (let container control)

### 2. Graph Component Configuration

In the page layout where `dcc.Graph` is used:

```python
dcc.Graph(
    figure=create_chart_function(data),
    className="mb-4",
    config={'staticPlot': True, 'displayModeBar': False},  # CRITICAL: Static rendering
    style={'height': '400px', 'width': '100%'}  # CRITICAL: Force container size
)
```

**Key fixes:**
- `staticPlot: True` - Completely disables interactivity and resizing
- `displayModeBar: False` - Removes toolbar
- `style={'height': '400px'}` - Forces container height limit

### 3. Avoid These Patterns

**DON'T:**
- ❌ Use `fill='tozeroy'` (caused issues with convergence chart)
- ❌ Set `width` in layout when using full-width rows
- ❌ Use `nticks` alone without `fixedrange`
- ❌ Leave `autosize` unset (defaults can cause issues)

## Charts Fixed

1. ✅ Training Loss (`create_loss_curve`)
2. ✅ Convergence & Stability (`create_convergence_chart`)

## Charts to Check

Review these charts if similar issues appear:

- [ ] Gradient Norm (`create_gradient_norm_chart`)
- [ ] GPU Temperature (`create_gpu_temperature_chart`)
- [ ] GPU Power (`create_gpu_power_chart`)
- [ ] GPU Utilization (`create_gpu_utilization_chart`)
- [ ] GPU Memory (`create_gpu_memory_chart`)
- [ ] System Resources (`create_system_resources_chart`)
- [ ] Learning Rate (`create_learning_rate_chart`)
- [ ] Level Progression (`create_level_progression_chart`)
- [ ] Cross-Modal Alignment (`create_cross_modal_alignment_chart`)

## Files Modified

- `src/utils/dashboard/components/live_metrics.py` - Chart creation functions
- `src/utils/dashboard/pages/experiment_detail.py` - Graph component configuration

## Testing

To verify the fix works:
1. Open experiment page in dashboard
2. Scroll to make chart visible in viewport
3. Watch for ~10 seconds
4. Chart should remain fixed size (not grow)
5. Test in both Chrome/Chromium and Firefox

## Notes

- The issue only occurred when charts were **visible in viewport** (on-screen)
- Charts would stop growing when scrolled out of view
- This suggests a Plotly responsive rendering loop was triggered by viewport intersection
- The fix essentially "locks down" the chart to prevent any dynamic resizing
