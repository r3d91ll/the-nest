# Inference Tab with Live Activation Visualization

**Date**: 2025-11-07
**Status**: 📋 Specification (Not Yet Implemented)
**Priority**: Post-Training Feature

---

## Overview

Add inference testing capability to each experiment's dashboard with real-time layer activation visualization.

---

## Layout Design

### Split-Screen Layout (50/50)

**Left Half: Chat Interface**
- Checkpoint selector dropdown
- Load model button
- Chat history display (scrollable)
- Text input area
- Send/Clear buttons

**Right Half: Live Activation Visualization**
- Summary stats cards (Dominant Layer, Active Neurons)
- Real-time activation chart (updates on each inference)
  - Bar chart: Activation magnitude per layer
  - Line overlay: Active neuron count per layer
  - Reference line at 256 (primitives hypothesis)
- Layer-by-layer breakdown table

---

## Required Features

### 1. Model Loading
```python
# Load checkpoint from experiment's runs directory
checkpoint_path = experiments/{exp_name}/runs/{run_id}/checkpoints/final.pt
model = InstrumentedBDH(config)
model.load_state_dict(checkpoint['model'])
model.eval()
```

### 2. Inference with Activation Capture
```python
# User types message
user_input = "Solve: 2 + 2 = ?"

# Encode
input_tensor = encode_text(user_input)

# Get activations
xy_sparse = model.get_hebbian_activations(input_tensor)

# Compute layer stats
layer_stats = compute_layer_activations(xy_sparse)
# Returns: {
#   'layer_means': [0.05, 0.12, ...],  # 12 values
#   'active_neurons': [240, 180, ...],  # 12 values
#   'dominant_layer': 0,
#   'dominant_count': 240
# }

# Generate response
logits = model(input_tensor)
response = decode_text(logits.argmax(dim=-1))
```

### 3. Real-Time Visualization Update
- Chart updates immediately after each inference
- Shows which layers "lit up" for that specific input
- Dominant layer highlighted
- Active neuron count compared to 256 baseline

---

## Technical Implementation

### Files to Modify/Create

1. **`src/utils/dashboard/pages/inference.py`** (EXISTS - needs enhancement)
   - Add activation visualization
   - Add InstrumentedBDH wrapper
   - Add layer stats computation

2. **`src/utils/dashboard/pages/experiment_detail.py`**
   - Add "💬 Inference" tab alongside existing tabs
   - Pass experiment context to inference page

3. **`src/utils/dashboard/components/inference_viz.py`** (NEW)
   - `create_activation_chart()` - Dual-axis chart
   - `create_layer_breakdown()` - Detailed table
   - `format_activation_stats()` - Summary cards

### Data Flow

```
User Input
    ↓
InstrumentedBDH.get_hebbian_activations()
    ↓
xy_sparse: (B, n_layers, nh, T, N)
    ↓
compute_layer_activations()
    ↓
{layer_means, active_neurons, dominant_layer}
    ↓
create_activation_chart()
    ↓
Plotly Figure (displayed in dashboard)
```

---

## Use Cases

### Use Case 1: Test 256 Primitives Hypothesis
**Scenario**: After training, test if Layer 0 consistently uses ~256 neurons

**Steps**:
1. Load trained model checkpoint
2. Input: "What is 2+2?"
3. Observe: Layer 0 active neuron count
4. Input: "The sky is blue"
5. Observe: Layer 0 active neuron count again
6. **Hypothesis Test**: Does Layer 0 stay around 256 across different inputs?

### Use Case 2: Compare Layer Specialization
**Scenario**: See which layers activate for different task types

**Steps**:
1. Input: Math problem → Observe dominant layer
2. Input: Literary text → Observe dominant layer
3. Input: Logical puzzle → Observe dominant layer
4. **Analysis**: Do different tasks activate different layers?

### Use Case 3: Debug Model Behavior
**Scenario**: Model gives unexpected output

**Steps**:
1. Input problematic text
2. Observe activation pattern
3. Identify which layers are (or aren't) activating
4. **Diagnosis**: Is Layer 0 collapsed? Is a specific layer dominating?

---

## UI Mockup

```
┌─────────────────────────────────┬─────────────────────────────────┐
│  💬 Chat Interface              │  🧬 Layer Activations (Live)    │
├─────────────────────────────────┼─────────────────────────────────┤
│                                 │  ┌──────────┐ ┌───────────────┐ │
│  Checkpoint: [final.pt    ▼]    │  │Dominant  │ │Active Neurons │ │
│  [Load Model]                   │  │Layer: 0  │ │Count: 245     │ │
│                                 │  └──────────┘ └───────────────┘ │
│  ┌───────────────────────────┐ │                                 │
│  │ Chat History              │ │  ┌─────────────────────────────┐│
│  │                           │ │  │ Layer Activation Chart      ││
│  │ User: What is 2+2?        │ │  │                             ││
│  │ Bot: 2+2 = 4              │ │  │   ██████ ← Layer 0 (256)    ││
│  │                           │ │  │   ████   ← Layer 1          ││
│  │                           │ │  │   ███    ← Layer 2          ││
│  │                           │ │  │   ...                        ││
│  └───────────────────────────┘ │  └─────────────────────────────┘│
│                                 │                                 │
│  ┌───────────────────────────┐ │  Layer Breakdown:               │
│  │ Your message...           │ │  L0: 245 active (96% of 256)   │
│  │                           │ │  L1: 180 active                 │
│  └───────────────────────────┘ │  L2: 150 active                 │
│  [Send] [Clear History]        │  ...                            │
└─────────────────────────────────┴─────────────────────────────────┘
```

---

## Integration with Existing Dashboard

### Add Tab to Experiment Detail Page

**File**: `src/utils/dashboard/pages/experiment_detail.py`

```python
# After "🧬 BDH Metrics" tab, add:
dbc.Tab(
    create_inference_layout(experiment_name, run_id, experiment_dir),
    label="💬 Inference",
    tab_id="inference"
),
```

### Context Passed to Inference Tab
- `experiment_name`: "BDH_Paper_500M"
- `run_id`: "20251107_111542"
- `experiment_dir`: Path to experiment folder

---

## Dependencies

### Python Requirements (Already Installed)
- ✅ torch
- ✅ dash
- ✅ dash-bootstrap-components
- ✅ plotly

### Model Requirements
- ✅ InstrumentedBDH class (exists in train.py)
- ✅ get_hebbian_activations() method
- ✅ compute_layer_activations() function
- ✅ Trained checkpoint file (*.pt)

---

## Implementation Phases

### Phase 1: Basic Inference (Minimal)
- Load model checkpoint
- Simple chat interface
- Text in, text out
- No visualization yet

### Phase 2: Add Activation Capture
- Integrate InstrumentedBDH
- Capture xy_sparse on each inference
- Compute layer stats
- Display in text/table

### Phase 3: Full Visualization (Target)
- Dual-axis Plotly chart
- Real-time updates
- Interactive hover
- Export activation data

---

## Testing Checklist

### Before Launch
- [ ] Model loads without errors
- [ ] Inference produces output
- [ ] Activations captured correctly
- [ ] Chart renders without errors
- [ ] Updates on each inference

### After Launch
- [ ] Test with multiple checkpoints
- [ ] Test across different experiments
- [ ] Verify Layer 0 active neuron counts
- [ ] Compare activation patterns across input types
- [ ] Export activation data for analysis

---

## Future Enhancements

### Nice-to-Have Features
1. **Activation Heatmap**: 2D heatmap showing all neurons across all layers
2. **Comparative Mode**: Compare activations from two different inputs side-by-side
3. **Export Activations**: Download xy_sparse tensor for offline analysis
4. **Neuron Inspection**: Click on specific neurons to see their activation history
5. **Batch Inference**: Test multiple inputs at once, show aggregate statistics
6. **Attention Visualization**: Show attention patterns alongside activations
7. **Temperature Control**: Adjust sampling temperature for generation
8. **Beam Search**: Multiple output candidates with their activation patterns

---

## Why This Matters

**For Research**:
- Direct validation of 256 primitives hypothesis
- Layer specialization evidence
- Task-specific activation patterns
- Debugging unexpected model behavior

**For Development**:
- Immediate feedback during model testing
- Identify layer collapse or specialization issues
- Compare trained vs untrained activation patterns
- Validate Hebbian learning effectiveness

**For Publications**:
- Visual evidence of layer specialization
- Quantitative primitive analysis
- Activation pattern comparisons across tasks
- Foundation for "what the model learned" narratives

---

**Status**: ✅ Specification Complete
**Next Step**: Implement after training completes and checkpoint is available
**Priority**: High - Core research validation tool
