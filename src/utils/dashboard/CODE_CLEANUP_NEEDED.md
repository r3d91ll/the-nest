# Dashboard Code Cleanup Required

**Date Identified**: 2025-11-08
**Priority**: Medium (Technical Debt)
**Status**: Deferred until next testing cycle completes

---

## Issues Identified

### 1. Debug Print Statements (53 instances)
**File**: `components/live_metrics.py`
**Issue**: 53 debug print statements left in production code from troubleshooting chart growth issue

**Impact**:
- Clutters logs
- Minor performance overhead
- Unprofessional in production

**Examples**:
```python
print(f"[DEBUG] GPU Utilization: {len(iterations)} points")
print(f"[DEBUG] GPU util iterations (x): first={iterations[:3]}, last={iterations[-3:]}")
print(f"[DEBUG] Loss curve: {len(iterations)} points")
```

**Action Required**: Remove all `print(.*DEBUG` statements

### 2. Deprecated/Backup Files (3 files)
**Files**:
- `live_monitor_single_experiment.py.backup`
- `live_monitor.py.DEPRECATED`
- `gallery.py.DEPRECATED`

**Issue**: Old files from dashboard refactoring still present

**Impact**:
- Confusing for developers
- Wasted disk space
- Potential import confusion

**Action Required**: Delete these files entirely

### 3. Commented-Out Code
**Status**: Not yet audited
**Action Required**: Scan all dashboard files for large commented-out code blocks and remove

### 4. Unused Imports
**Status**: Not yet audited
**Action Required**: Run linter to identify and remove unused imports

---

## Cleanup Checklist

- [ ] Remove all DEBUG print statements from `live_metrics.py` (53 instances)
- [ ] Delete `.DEPRECATED` and `.backup` files (3 files)
- [ ] Audit and remove commented-out code blocks
- [ ] Remove unused imports (run `ruff check --select F401`)
- [ ] Clear Python cache after cleanup: `find . -type d -name __pycache__ -exec rm -rf {} +`
- [ ] Test dashboard fully after cleanup

---

## Estimated Cleanup Time

**30-45 minutes** for complete cleanup and verification

---

## Notes

This cleanup became necessary after extended troubleshooting session for chart growth issue. Debug statements were added to diagnose the problem but were never removed after fix was identified.

**Root Cause of Chart Growth**: Responsive grid layout (`dbc.Row` with `md=6`) was causing browser layout recalculations. Fixed by switching to vertical stacked layout with explicit `style={'height': '400px', 'width': '100%'}` to match Training Metrics tab pattern.

**Final Fix Applied**:
- Removed `dbc.Row` / `dbc.Col` grid layout
- Added explicit height/width to prevent resizing
- Removed explicit x-axis range calculations
- Charts now behave identically to Training Metrics tab (no growth)

---

## When to Execute

**Trigger**: After current progressive layer experiments complete (BDH_Progressive_85-L0 and BDH_Progressive_256-Full)

**Safe to execute**: When no active training runs depend on dashboard monitoring
