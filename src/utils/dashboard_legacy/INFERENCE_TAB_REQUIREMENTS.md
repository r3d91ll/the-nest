# Inference Tab Requirements - Updated

**Date**: 2025-11-07
**Status**: 📋 Requirements Finalized
**Priority**: Post-Training Implementation

---

## Core Design Decisions

### 1. ✅ Per-Experiment Inference Tab (Not Global)
**Why**:
- Keeps inference tied to specific experiment context
- Avoids UI clutter with many experiments
- Clear which checkpoint/model is being tested
- Better organization for research workflow

**Location**: New tab in experiment detail page
- Path: `/experiment/{exp_name}/{run_id}` → "💬 Inference" tab
- Alongside: Training Metrics, BDH Metrics, System Resources, etc.

---

## Critical Requirements

### Requirement 1: Dynamic GPU Detection & Selection

**Must-Have Features**:
```python
# Auto-detect available GPUs
import torch
available_gpus = torch.cuda.device_count()
gpu_options = [
    {'label': 'CPU', 'value': 'cpu'},
    *[{'label': f'GPU {i} ({torch.cuda.get_device_name(i)})',
       'value': f'cuda:{i}'}
      for i in range(available_gpus)]
]
```

**UI Component**:
```
┌─────────────────────────────────┐
│ Device Selection:               │
│ ○ CPU                           │
│ ● GPU 0 (NVIDIA RTX 4090) ←─────── Auto-detected, not hardcoded
│ ○ GPU 1 (NVIDIA RTX 4090)       │
│ ○ GPU 2 (NVIDIA RTX 4090)       │
└─────────────────────────────────┘
```

**Requirements**:
- ✅ Detect GPUs dynamically (no hardcoded GPU count)
- ✅ Show GPU names from `torch.cuda.get_device_name()`
- ✅ Allow CPU fallback
- ✅ Default to GPU 0 if available, else CPU
- ✅ Works on any machine (1 GPU, 3 GPUs, 8 GPUs, no GPU)

**Code Portability**:
```python
# ✅ CORRECT - Dynamic detection
def get_available_devices():
    devices = [{'label': 'CPU', 'value': 'cpu'}]
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            name = torch.cuda.get_device_name(i)
            devices.append({'label': f'GPU {i}: {name}', 'value': f'cuda:{i}'})
    return devices

# ❌ WRONG - Hardcoded
DEVICES = ['cpu', 'cuda:0', 'cuda:1', 'cuda:2']  # Don't do this!
```

---

### Requirement 2: Reliable Model Load/Unload

**Problem**: GPU memory not freed when switching models

**Solution**: Explicit model cleanup

```python
def load_model(checkpoint_path: Path, device: str):
    """Load model with proper cleanup."""
    global loaded_model  # Or use session storage

    # CRITICAL: Unload previous model first
    if loaded_model is not None:
        del loaded_model
        torch.cuda.empty_cache()  # Free GPU memory
        gc.collect()  # Python garbage collection

    # Load new model
    checkpoint = torch.load(checkpoint_path, map_location='cpu')  # Load to CPU first
    config = checkpoint['config']

    model = InstrumentedBDH(config)
    model.load_state_dict(checkpoint['model'])
    model.to(device)  # Move to selected device
    model.eval()

    loaded_model = model
    return model, config
```

**UI Feedback**:
```
┌────────────────────────────────────────┐
│ Model Status:                          │
│ ✓ Loaded: checkpoint_iter_50000.pt     │
│   Device: GPU 0 (NVIDIA RTX 4090)      │
│   Memory: 1.2GB / 24GB                 │
│                                        │
│ [Switch Checkpoint] [Unload Model]    │
└────────────────────────────────────────┘
```

**Unload Button**:
- Explicitly free GPU memory
- Clear model from memory
- Reset UI state
- Show "No model loaded" status

---

## UI Layout (Updated)

### Split-Screen Design (50/50)

```
┌─────────────────────────────────┬─────────────────────────────────┐
│  💬 Chat Interface              │  🧬 Layer Activations (Live)    │
├─────────────────────────────────┼─────────────────────────────────┤
│                                 │                                 │
│  ┌─────────────────────────┐   │  ┌────────────────────────────┐│
│  │ Device: [GPU 0 ▼]       │   │  │ Dominant Layer: —          ││
│  │ Checkpoint: [iter_5k ▼] │   │  │ Active Neurons: —          ││
│  │ [Load Model]            │   │  │ GPU Memory: —              ││
│  └─────────────────────────┘   │  └────────────────────────────┘│
│                                 │                                 │
│  Model Status:                  │  ┌────────────────────────────┐│
│  ✓ Loaded on GPU 0              │  │ Activation Chart           ││
│  Memory: 1.2GB                  │  │                            ││
│                                 │  │  [Live visualization here] ││
│  ┌─────────────────────────┐   │  │                            ││
│  │ Chat History            │   │  │                            ││
│  │                         │   │  └────────────────────────────┘│
│  │ User: Test input        │   │                                 │
│  │ Bot: Response...        │   │  Layer Breakdown:               │
│  └─────────────────────────┘   │  L0: 245 neurons (96% of 256)  │
│                                 │  L1: 180 neurons               │
│  ┌─────────────────────────┐   │  ...                           │
│  │ Your message...         │   │                                 │
│  └─────────────────────────┘   │                                 │
│  [Send] [Clear] [Unload Model] │                                 │
└─────────────────────────────────┴─────────────────────────────────┘
```

---

## Implementation Checklist

### Phase 1: Infrastructure
- [ ] Dynamic GPU detection function
- [ ] Model load/unload with memory cleanup
- [ ] Device selector dropdown (CPU + all available GPUs)
- [ ] Checkpoint selector (from experiment's checkpoints/)
- [ ] Status display (model loaded, device, memory usage)

### Phase 2: Chat Interface
- [ ] Text input area
- [ ] Chat history display
- [ ] Send button with inference trigger
- [ ] Clear chat button
- [ ] Loading indicator during inference

### Phase 3: Activation Visualization
- [ ] Capture xy_sparse during inference
- [ ] Compute layer stats (active neurons, magnitude)
- [ ] Dual-axis chart (activation magnitude + neuron counts)
- [ ] 256 primitives reference line
- [ ] Update chart in real-time after each inference

### Phase 4: Memory Management
- [ ] Unload model button with safety check
- [ ] GPU utilization monitoring before unload
- [ ] Confirmation dialog if GPU is active (training protection)
- [ ] Automatic cleanup when switching checkpoints
- [ ] Error handling for out-of-memory

---

## Code Structure

### Files to Create/Modify

1. **`src/utils/dashboard/components/inference_tab.py`** (NEW)
   ```python
   def create_inference_tab(experiment_dir: Path, latest_run: Path) -> html.Div:
       """Create inference tab layout."""
       pass

   def get_available_devices() -> List[Dict]:
       """Detect all available GPUs + CPU."""
       pass

   def load_model_safe(checkpoint_path: Path, device: str):
       """Load model with cleanup."""
       pass

   def unload_model_safe():
       """Unload model and free memory."""
       pass
   ```

2. **`src/utils/dashboard/pages/experiment_detail.py`** (MODIFY)
   ```python
   from components.inference_tab import create_inference_tab

   # Add after Snapshot Analysis tab:
   dbc.Tab(
       create_inference_tab(experiment_dir, latest_run),
       label="💬 Inference",
       tab_id="inference"
   ),
   ```

3. **Callbacks** (in app.py or separate callbacks file)
   ```python
   @callback(
       Output('model-status', 'children'),
       Output('activation-chart', 'figure'),
       Input('send-btn', 'n_clicks'),
       State('user-input', 'value'),
       State('device-selector', 'value'),
       State('checkpoint-selector', 'value')
   )
   def handle_inference(n_clicks, user_input, device, checkpoint):
       # Load model if not loaded
       # Run inference
       # Capture activations
       # Update chart
       # Return response
       pass
   ```

---

## Safety: Prevent Accidental Training Termination

### Problem: User clicks "Unload Model" while training is running
```
User in Dashboard → Clicks "Unload Model" → Kills training job accidentally
                                             ↓
                                        DISASTER! 😱
```

### Solution: GPU Utilization Check Before Unload

```python
def check_gpu_safety(device: str) -> Dict[str, any]:
    """Check if it's safe to unload model from GPU."""
    if not device.startswith('cuda'):
        return {'safe': True, 'reason': 'CPU device'}

    gpu_id = int(device.split(':')[1])

    # Get GPU utilization
    import pynvml
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_id)
    utilization = pynvml.nvmlDeviceGetUtilizationRates(handle)
    gpu_util = utilization.gpu

    # Get memory info
    mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
    mem_used_gb = mem_info.used / 1e9
    mem_total_gb = mem_info.total / 1e9

    pynvml.nvmlShutdown()

    # Safety thresholds
    HIGH_UTIL_THRESHOLD = 80  # 80% GPU utilization = likely training
    HIGH_MEM_THRESHOLD = 5.0  # 5GB+ memory = likely has model loaded

    is_high_util = gpu_util > HIGH_UTIL_THRESHOLD
    is_high_mem = mem_used_gb > HIGH_MEM_THRESHOLD

    if is_high_util and is_high_mem:
        return {
            'safe': False,
            'gpu_util': gpu_util,
            'mem_used': mem_used_gb,
            'mem_total': mem_total_gb,
            'reason': 'High GPU utilization detected - possible training job running!'
        }
    else:
        return {
            'safe': True,
            'gpu_util': gpu_util,
            'mem_used': mem_used_gb,
            'mem_total': mem_total_gb,
            'reason': 'GPU appears idle'
        }
```

### UI Flow: Unload Model Button

**Scenario 1: GPU Idle (Safe)**
```
User clicks [Unload Model]
    ↓
Check GPU: 5% utilization, 1.2GB memory
    ↓
✓ Safe to unload
    ↓
Model unloaded immediately
    ↓
Status: "Model unloaded successfully"
```

**Scenario 2: GPU Active (WARNING)**
```
User clicks [Unload Model]
    ↓
Check GPU: 95% utilization, 8.5GB memory
    ↓
⚠️ NOT SAFE - Show confirmation dialog:

┌─────────────────────────────────────────────┐
│  ⚠️  Warning: GPU Appears to be Training    │
├─────────────────────────────────────────────┤
│  GPU 0 Status:                              │
│  • Utilization: 95%                         │
│  • Memory Used: 8.5 GB / 24 GB              │
│                                             │
│  This GPU may have an active training job.  │
│  Unloading could terminate the training!    │
│                                             │
│  Are you sure you want to proceed?          │
│                                             │
│  [Cancel]  [Yes, Unload Anyway]            │
└─────────────────────────────────────────────┘
```

**Scenario 3: Inference Model (Medium)**
```
User clicks [Unload Model]
    ↓
Check GPU: 15% utilization, 1.5GB memory
    ↓
✓ Safe (low utilization)
    ↓
Model unloaded immediately
```

### Implementation: Confirmation Modal

```python
@callback(
    Output('unload-confirmation-modal', 'is_open'),
    Output('unload-warning-message', 'children'),
    Input('unload-model-btn', 'n_clicks'),
    State('device-selector', 'value'),
    prevent_initial_call=True
)
def check_unload_safety(n_clicks, device):
    if n_clicks is None:
        return False, ""

    safety = check_gpu_safety(device)

    if safety['safe']:
        # Direct unload (no modal)
        unload_model_safe()
        return False, ""
    else:
        # Show warning modal
        warning_msg = html.Div([
            html.H5(f"⚠️ GPU {device} appears to be active!"),
            html.P(f"Utilization: {safety['gpu_util']:.1f}%"),
            html.P(f"Memory: {safety['mem_used']:.1f} GB / {safety['mem_total']:.1f} GB"),
            html.Hr(),
            html.P("This GPU may have an active training job running."),
            html.P("Unloading could terminate the training process!", className="text-danger"),
            html.P("Are you sure you want to proceed?", className="fw-bold")
        ])
        return True, warning_msg
```

---

## GPU Memory Management Strategy

### Problem: Multiple models loaded = OOM
```
GPU 0: [Model A: 2GB] [Model B: 2GB] [Model C: 2GB] = 6GB used
        ↓
      OOM Error!
```

### Solution: Explicit cleanup before load
```python
def load_model_safe(checkpoint_path, device):
    # Step 1: Unload previous model
    global current_model
    if current_model is not None:
        del current_model
        current_model = None

    # Step 2: Free GPU memory
    if device.startswith('cuda'):
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    # Step 3: Python GC
    import gc
    gc.collect()

    # Step 4: Load new model (to CPU first)
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model = InstrumentedBDH(checkpoint['config'])
    model.load_state_dict(checkpoint['model'])

    # Step 5: Move to target device
    model.to(device)
    model.eval()

    current_model = model
    return model
```

---

## Device Selection Best Practices

### ✅ DO:
```python
# Detect dynamically
devices = get_available_devices()

# Default to first available GPU, fallback to CPU
default_device = 'cuda:0' if torch.cuda.is_available() else 'cpu'

# Show device info
device_info = {
    'name': torch.cuda.get_device_name(0),
    'memory_total': torch.cuda.get_device_properties(0).total_memory / 1e9,
    'memory_allocated': torch.cuda.memory_allocated(0) / 1e9
}
```

### ❌ DON'T:
```python
# Hardcode GPU count
GPUS = ['cuda:0', 'cuda:1', 'cuda:2']  # BAD!

# Assume GPU exists
model.to('cuda:0')  # What if no GPU?

# Forget to free memory
model2 = load_model(ckpt2)  # model1 still in memory!
```

---

## Testing Scenarios

### Scenario 1: Single GPU Machine (Partner's Setup)
- Detects: CPU, GPU 0
- Default: GPU 0
- Works: ✓

### Scenario 2: Multi-GPU Machine (Your Setup)
- Detects: CPU, GPU 0, GPU 1, GPU 2
- Default: GPU 0
- User can select: Any GPU
- Works: ✓

### Scenario 3: No GPU Machine (CI/Development)
- Detects: CPU only
- Default: CPU
- Works: ✓ (slower but functional)

### Scenario 4: Switch Checkpoint
1. Load checkpoint A on GPU 0
2. Click "Unload Model"
3. GPU memory freed
4. Load checkpoint B on GPU 1
5. Works: ✓

---

## Why This Design Works

**For You (3 GPUs)**:
- Can select any GPU (0, 1, or 2) for inference
- Switch between checkpoints without conflicts
- Test multiple models on different GPUs simultaneously (via multiple browser tabs)

**For Partner (Different Setup)**:
- Code auto-detects their GPU(s)
- No configuration changes needed
- Works with 1 GPU, 4 GPUs, or no GPU
- Same UI, adapted to their hardware

**For Research**:
- Always know which experiment/checkpoint is loaded
- No confusion between different model versions
- Clean memory management prevents OOM errors
- Reproducible setup across different machines

---

## Summary

**Key Principles**:
1. ✅ **Per-experiment inference** (not global)
2. ✅ **Dynamic GPU detection** (no hardcoded counts)
3. ✅ **Explicit model unload** (reliable memory management)
4. ✅ **Device selector** (CPU + all detected GPUs)
5. ✅ **Portable code** (works on any machine configuration)

**Next Steps**:
1. Wait for training to complete
2. Checkpoint created
3. Implement inference tab with these requirements
4. Test on your 3-GPU machine
5. Verify partner can use on their machine without code changes

---

**Status**: ✅ Requirements Complete
**Implementation**: After training checkpoint available
