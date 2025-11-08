# Active Neurons Metric Added

**Date**: 2025-11-07
**Status**: ✅ Complete

---

## Summary

Added new metric to track **count of active (non-zero) neurons per layer** to directly test the "256 primitives" hypothesis for Layer 0.

---

## What Changed

### 1. Training Script (`code/train.py`)

**Function**: `compute_layer_activations()`

**New Metrics Added**:
- `layer_0_active_neurons` through `layer_11_active_neurons` - Count of active neurons per layer
- `dominant_active_layer` - Layer with most active neurons
- `dominant_active_count` - Max active neuron count

**Implementation**:
```python
# Count of active neurons (non-zero after ReLU)
# Average across batch and sequence length
active_count = (layer_data > 0).float().mean(dim=(0, 2)).sum().item()
```

**Why This Matters**:
- Previous metric: Mean magnitude of activations (indirect measure)
- New metric: Direct count of how many neurons are active
- Tests hypothesis: Layer 0 should concentrate ~256 active neurons (primitives)

---

### 2. Dashboard (`src/utils/dashboard/`)

**New Chart Function**: `create_active_neurons_chart()`

**File**: `src/utils/dashboard/components/live_metrics.py`

**Features**:
- Plots active neuron count for all 12 layers over time
- Horizontal line at 256 (hypothesis: 256 primitives)
- Auto-adapts to model size (6, 12, 16 layers)
- Same color scheme as layer activations chart

**Added to Tab**: 🧬 BDH Metrics

**Location**: Between "Layer Activations" and "Phase Progression"

---

## Updated Metrics List

### Total Metrics: 41 (was 29)

**New Metrics (12 per layer)**:
- `layer_0_active_neurons` through `layer_11_active_neurons` (12 metrics)
- `dominant_active_layer` (1 metric)
- `dominant_active_count` (1 metric)

---

## Hypothesis Test

**Hypothesis**: Layer 0 acts as a "brainstem bottleneck" concentrating ~256 fundamental primitives.

**How to Test**:
1. Launch training and monitor dashboard
2. Navigate to 🧬 BDH Metrics tab
3. Watch "Active Neurons per Layer" chart
4. Look for Layer 0 converging to ~256 active neurons
5. Compare Layer 0 vs other layers

**Expected Result**:
- Layer 0: ~256 active neurons (at or near green line)
- Other layers: Variable counts (more or less than 256)
- Layer 0 dominance: Consistently highest or among highest

**Alternative Outcomes**:
- If Layer 0 has significantly fewer active neurons: Primitives may be <256
- If Layer 0 has significantly more: Primitives may be >256 or not concentrated
- If all layers similar: No layer specialization (hypothesis falsified)

---

## Dashboard Updates

### BDH Metrics Tab (🧬)

**New Chart Order**:
1. BDH Core Metrics (Hebbian, D_eff, β)
2. Layer Activations - Mean Magnitude
3. **Active Neurons per Layer** (NEW)
4. Phase Progression

---

## Files Modified

### Training
1. `experiments/BDH_Paper_500M/code/train.py`
   - Updated `compute_layer_activations()` (+12 lines)
   - Added active neuron counting logic

### Dashboard
1. `src/utils/dashboard/components/live_metrics.py`
   - Added `create_active_neurons_chart()` (+63 lines)

2. `src/utils/dashboard/pages/experiment_detail.py`
   - Added import for `create_active_neurons_chart`
   - Added chart to BDH Metrics tab (+3 lines)

### Documentation
1. `experiments/BDH_Paper_500M/DASHBOARD_READY.md`
   - Updated to reflect 4 charts (was 3)
   - Added active neurons metrics to examples

2. `experiments/BDH_Paper_500M/ACTIVE_NEURONS_METRIC_ADDED.md` (THIS FILE)

---

## Testing

### Before Launch
- [x] Metric computation added to training script
- [x] Dashboard chart function created
- [x] Chart added to BDH Metrics tab
- [x] Documentation updated

### After Launch (User to Verify)
- [ ] Metrics appear in `metrics.jsonl` (layer_0_active_neurons, etc.)
- [ ] Dashboard displays "Active Neurons per Layer" chart
- [ ] Green line at 256 is visible
- [ ] All 12 layers shown with different colors
- [ ] Real-time updates work

---

## How to Verify

1. **Start Training**:
   ```bash
   cd /home/todd/olympus/models/BDH/experiments/BDH_Paper_500M/code
   python3 train.py --clean-start --max-iters 100000 --lr 0.0001 --device cuda
   ```

2. **Launch Dashboard** (separate terminal):
   ```bash
   cd /home/todd/olympus/models/BDH
   python3 -m src.utils.dashboard.app --port 8080
   ```

3. **Check Metrics** (after 100 iterations):
   ```bash
   tail -1 ../runs/latest/metrics.jsonl | python3 -m json.tool | grep active_neurons
   ```

   Should show:
   ```json
   "layer_0_active_neurons": 256.4,
   "layer_1_active_neurons": 178.2,
   ...
   ```

4. **View Dashboard**:
   - Access: http://localhost:8080
   - Navigate to: BDH_Paper_500M/{timestamp}
   - Tab: 🧬 BDH Metrics
   - Scroll to: "Active Neurons per Layer (256 Primitives Hypothesis)"

---

**Status**: ✅ Ready for training launch
**Next**: User starts training and monitors active neuron counts
