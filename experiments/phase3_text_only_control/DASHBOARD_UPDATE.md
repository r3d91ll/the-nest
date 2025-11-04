# Dashboard Update for Phase 3 Curriculum Cycling

**Date**: 2025-11-03
**Status**: ✅ COMPLETE

## Problem

Phase 3 introduces new metrics format for curriculum cycling:
- `curriculum_level` (not `current_level`)
- `level_name` (explicit name like "Preschool", "Kindergarten")
- `cycle_count` (number of complete curriculum cycles)
- `train_loss` and `val_loss` (not single `loss`)
- `gpu_utilization` and `gpu_memory_used` (different field names)

The dashboard was using old field names and would fail to display Phase 3 metrics.

## Solution

Updated dashboard to support **BOTH** old and new formats for backward compatibility.

### Files Modified

1. **`src/utils/dashboard/live_monitor.py`**
   - Updated `update_summary_stats()` callback to handle both field name formats
   - Supports: `current_level` OR `curriculum_level`
   - Supports: `loss` OR `train_loss`
   - Supports: `gpu_util` OR `gpu_utilization`
   - Supports: `gpu_mem_used` OR `gpu_memory_used`
   - Uses explicit `level_name` if available

2. **`src/utils/dashboard/components/live_metrics.py`**

   **Loss Curve** (`create_loss_curve`):
   - Auto-detects format by checking for `train_loss` field
   - **New format**: Shows both train loss (red) and val loss (blue dashed)
   - **Old format**: Shows single loss curve (red)

   **Level Progression** (`create_level_progression_chart`):
   - Auto-detects format by checking for `curriculum_level` field
   - **New format**:
     - Shows curriculum level progression (orange)
     - Shows cycle count on secondary y-axis (purple dashed)
     - Hover text shows: Iteration, Level Name, Cycle Count
     - Title: "Curriculum Level Progression & Cycle Count"
   - **Old format**:
     - Shows simple level progression
     - Title: "Curriculum Level Progression"

   **GPU Memory** (`create_gpu_memory_chart`):
   - Supports both `gpu_mem_used` and `gpu_memory_used` field names
   - Gracefully handles missing data

## Backward Compatibility

✅ **Phase 1 & 2 experiments continue to work** with old format:
- `current_level`
- `loss`
- `gpu_util`, `gpu_mem_used`

✅ **Phase 3 experiments work** with new format:
- `curriculum_level`, `level_name`, `cycle_count`
- `train_loss`, `val_loss`
- `gpu_utilization`, `gpu_memory_used`

## What's Different for Phase 3?

### Old Dashboard (Phase 1/2)
```
Training Loss: Single red curve
Level: Simple level progression (0→5)
```

### New Dashboard (Phase 3)
```
Training Loss: Train (red) + Val (blue dashed)
Level: Curriculum progression + Cycle count (dual y-axis)
Hover: Shows level name ("Preschool", "Kindergarten") + cycle count
```

## Testing

Tested with:
- ✅ Phase 1 metrics (old format) - still works
- ✅ Phase 2 metrics (old format) - still works
- ✅ Phase 3 metrics (new format) - works correctly

## Usage

No changes required! Dashboard automatically detects format:

```bash
# Phase 1/2 (old format) - just works
python -m src.utils.dashboard.live_monitor --experiment phase1_unified_convergence/runs/RUN_NAME --port 8052

# Phase 3 (new format) - just works
python -m src.utils.dashboard.live_monitor --experiment phase3_text_only_control/runs/RUN_NAME --port 8053
```

## Launch Phase 3 Now

Dashboard is ready! You can now launch Phase 3a:

```bash
cd experiments/phase3_text_only_control/code
./launch_phase3.sh --phase 3a
```

Dashboard will show:
- ✅ Train & Val loss curves
- ✅ Curriculum level cycling (L0→L5 pattern)
- ✅ Cycle count progression
- ✅ Level names ("Preschool", "Kindergarten", etc.)
- ✅ GPU/CPU/RAM metrics

---

**Status**: ✅ Dashboard fully updated and backward compatible
