# Inference Tab Safety Refactor

**Date**: 2025-11-07
**Status**: Complete

---

## Summary

Refactored GPU safety checks from unload to load operation, making the inference tab simpler and safer.

## Key Changes

### 1. Safety Check Moved to Load (Not Unload)

**Old Approach** (Problematic):
- Safety check on unload with confirmation modal
- Complex flow: unload button → check GPU → show modal → confirm → unload
- User could accidentally load on busy GPU, then get blocked trying to unload

**New Approach** (Better):
- Safety check on load to prevent conflicts
- Simple flow: load button → check GPU → allow or reject with helpful message
- Unload button simply unloads whatever we loaded (no modal)

### 2. GPU Safety Check Logic

Uses `pynvml` to detect if GPU is already in use:
- **High utilization**: >80% GPU usage
- **High memory**: >5GB allocated
- **Both conditions = unsafe**: Likely has active training job

**What happens on unsafe load attempt**:
```
⚠️ GPU cuda:2 appears to be in use!

Utilization: 95.3%
Memory: 12.5GB / 24.0GB

This GPU may have an active training job running.
Loading a model could cause memory issues or kill the training job.

Suggestions:
• Choose a different GPU (CPU or another GPU)
• Stop the training job first
• Wait for the training job to complete
```

### 3. Simplified Unload

**Old**: Complex callback with modal state management
**New**: Single straightforward callback

```python
@callback(
    Output('inference-model-status', 'children', allow_duplicate=True),
    Output('inference-send-btn', 'disabled', allow_duplicate=True),
    Input('inference-unload-btn', 'n_clicks'),
    State('inference-experiment-context', 'children'),
    State('inference-run-id', 'children'),
    prevent_initial_call=True
)
def perform_unload(unload_clicks, experiment_dir, run_id):
    """
    Unload the model that was loaded through this dashboard.

    Simple and safe - only unloads what we loaded, no GPU conflicts.
    """
    model_id = f"{experiment_dir}_{run_id}"
    if model_id not in _loaded_models:
        return dbc.Alert("No model loaded", color="warning"), True

    device = _loaded_models[model_id]['device']
    success, message = unload_model_safe(model_id, device)

    return success_or_error_alert, True  # Disable send button
```

### 4. Removed UI Components

**Deleted from `inference_tab.py`**:
- Unload confirmation modal
- Modal header/body/footer
- Cancel and confirm buttons

**Result**: Cleaner UI, simpler code

---

## Rationale

### Why Check on Load, Not Unload?

1. **Prevent Problems, Don't Manage Them**:
   - Better to prevent loading on busy GPU than to clean up the mess afterward
   - User never gets into a bad state that needs confirmation

2. **Unload Should Always Be Safe**:
   - We're only unloading models WE loaded through the dashboard
   - Not touching external training jobs
   - No need for confirmation

3. **Better User Experience**:
   - Clear error message at load time with suggestions
   - No scary modals asking "are you sure?"
   - Unload button works instantly when clicked

### How This Prevents Double-Loading

**Scenario**: Training job on GPU 2 using 12GB memory at 95% utilization

**Old Behavior**:
1. User loads inference model on GPU 2
2. ⚠️ Conflict! Now 2 models compete for memory
3. Possible training job crash
4. User tries to unload → modal: "Are you sure?"
5. Damage already done

**New Behavior**:
1. User tries to load inference model on GPU 2
2. ❌ Rejected immediately with clear message
3. User selects CPU or different GPU
4. ✅ No conflict, training continues safely

---

## Technical Details

### GPU Safety Check Function

```python
def check_gpu_safety(device: str) -> Dict:
    """
    Check if GPU is safe to load model on.

    Returns:
        {
            'safe': bool,
            'gpu_util': float,  # percentage
            'mem_used': float,  # GB
            'mem_total': float, # GB
            'reason': str
        }
    """
```

**Thresholds**:
- `HIGH_UTIL_THRESHOLD = 80`  # 80% GPU utilization
- `HIGH_MEM_THRESHOLD = 5.0`  # 5GB memory

### Model Tracking

Models stored in global dict with device info:
```python
_loaded_models = {
    'model_id': {
        'model': InstrumentedBDH(...),
        'device': 'cuda:2',
        'checkpoint_path': '/path/to/checkpoint.pt',
        'config': {...}
    }
}
```

Unload function uses this to free memory on correct device.

---

## Files Modified

1. **`inference_callbacks.py`**:
   - Moved safety check into `load_model_safe()`
   - Removed `handle_unload_modal` callback
   - Simplified `perform_unload` callback (no modal logic)

2. **`inference_tab.py`**:
   - Removed modal HTML components
   - Removed modal-related button IDs

---

## Testing

**Test Cases**:

1. **Load on idle GPU**: ✅ Should succeed
2. **Load on busy GPU**: ❌ Should reject with helpful message
3. **Unload after load**: ✅ Should unload cleanly
4. **Unload when nothing loaded**: ⚠️ Should show "No model loaded"
5. **Switch GPUs**: ✅ Unload from GPU A, load on GPU B

**Manual Test**:
```bash
# Terminal 1: Start training on GPU 0
cd experiments/BDH_Paper_500M/code
python train.py --device cuda:0

# Terminal 2: Launch dashboard
python -m src.utils.dashboard.app --port 8080

# Browser:
# 1. Try loading model on GPU 0 → Should reject (busy)
# 2. Load model on GPU 1 → Should succeed (idle)
# 3. Unload model → Should unload instantly
```

---

## Benefits

1. **Safety**: Prevents loading on busy GPUs (no training crashes)
2. **Simplicity**: Unload button just works (no modal)
3. **UX**: Clear error messages with actionable suggestions
4. **Code Quality**: Removed ~50 lines of modal logic
5. **Maintainability**: Single source of truth for safety logic

---

## Future Enhancements

Potential improvements (not implemented):

1. **Process Detection**: Use `nvidia-smi` to show which process is using GPU
2. **Memory Estimation**: Warn if model won't fit even on idle GPU
3. **Auto-Selection**: Suggest best available GPU for user
4. **Multi-Model**: Allow loading models on multiple GPUs simultaneously
5. **Memory Monitor**: Real-time GPU memory usage graph in dashboard

---

## Migration Notes

**For Users**:
- No changes to workflow
- Load button now prevents conflicts (better protection)
- Unload button works immediately (no confirmation needed)

**For Developers**:
- `check_gpu_safety()` now called in `load_model_safe()`
- Unload callback simplified (single callback, no modal)
- Modal UI components removed from `inference_tab.py`

---

**Implementation Date**: 2025-11-07
**Files Modified**: 2 files
**Lines Removed**: ~70 lines (modal logic + UI)
**Lines Added**: ~20 lines (safety check in load)
**Net Simplification**: ~50 lines removed
