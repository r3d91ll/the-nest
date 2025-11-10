# Phase 1 Terminology Fixes - Remaining Work

**Status**: Phase 1.1 complete (iteration_viz.py renamed)

**Remaining**: Large-scale find-and-replace across all dashboard files

---

## Strategy

Given the scope (357 "layer" references across multiple files), we should do this systematically:

### Option A: Automated Search & Replace (Fast but Risky)
```bash
# Pros: Fast, comprehensive
# Cons: Might break CSS/styling references, needs careful review

find . -name "*.py" -not -path "*DEPRECATED*" -not -path "*broken*" -exec \
  sed -i 's/layer_activations/iteration_activations/g; \
          s/layer_names/iteration_names/g; \
          s/layer_name/iteration_name/g; \
          s/Layer 0/Iteration 0/g; \
          s/layer 0/iteration 0/g' {} \;
```

### Option B: Manual File-by-File (Slow but Safe)
```bash
# Pros: Precise control, can add context-specific comments
# Cons: Time-consuming, ~20 files to update
```

### Option C: Hybrid Approach (RECOMMENDED)
1. Create backup of entire dashboard directory
2. Run automated replacements on key terms
3. Manual review and fix edge cases
4. Test dashboard still loads
5. Add BDH-specific tooltips and help text

---

## Critical Files to Update (Priority Order)

### 1. experiment_detail.py (1429 lines)
**Impact**: Main experiment view - most visible to users

**Changes needed**:
- Line 40: `create_layer_activations_chart` → `create_iteration_activations_chart`
- Lines 200-440: All "layer" → "iteration" in activation tracking
- Line 332: "Layer 0 Spotlight" → "Iteration 0 Analysis (First Pass Through Encoder)"
- Line 430: "Layer 0 Primitive Formation" → "Iteration 0 Sparse Encoding"

**Special handling**:
- Update comments to explain shared parameters
- Add tooltips: "Iteration N = Nth pass through shared encoder"

### 2. live_metrics.py (1653 lines)
**Impact**: Real-time metrics display

**Changes needed**:
- Search for all "layer_" variables
- Update chart titles and axis labels
- Add explanatory text about shared parameters

### 3. live_viz_3d.py (665 lines)
**Impact**: 3D architecture visualization

**Changes needed**:
- Line 34: "Layer-by-layer neuron inspection" → "Iteration-by-iteration activation analysis"
- Architecture diagram: Show ONE encoder box with iteration loops
- Line 77-79: Pedagogy primitive interpretation (layer0_topk affects iteration 0)

### 4. experiment_config.py (206 lines)
**Impact**: Configuration display and tooltips

**Changes needed**:
- block_size description: "Training batch size (NOT context window limit)"
- n_layer description: "Number of iterations through shared encoder"
- Add tooltip: "BDH has unlimited sequence length via recurrent state"

### 5. inference_tab.py & inference_callbacks.py
**Impact**: Model inference interface

**Changes needed**:
- Update architecture display
- Fix any layer references in inference code

### 6. All pages/*.py files
**Impact**: Various dashboard pages

**Changes needed**:
- Search each for "layer" references
- Update UI labels
- Fix function calls to renamed functions

---

## Specific Replacements

### Variable Names
```python
# OLD → NEW
layer_activations → iteration_activations
layer_names → iteration_names
layer_name → iteration_name
layer_data → iteration_data
layer_idx → iteration_idx
weights_by_layer → weights_by_iteration
gradients_by_layer → gradients_by_iteration
```

### UI Labels
```python
# OLD → NEW
"Layer 0" → "Iteration 0"
"Layer N" → "Iteration N"
"Layer-wise" → "Iteration-wise"
"Layer Selection" → "Iteration Selection"
"Layers: 6" → "Iterations: 6 (through shared encoder)"
```

### Chart Titles
```python
# OLD → NEW
"Layer Activations" → "Iteration Activations (Same Encoder Applied Repeatedly)"
"Mean Activation by Layer" → "Mean Activation by Iteration"
"Layer 0 Spotlight" → "Iteration 0 Analysis (First Pass Through Encoder)"
"Layer-wise Statistics" → "Iteration-wise Statistics"
```

### Comments & Docstrings
Add explanatory context:
```python
# OLD
"""Visualize layer-by-layer activations"""

# NEW
"""
Visualize iteration-by-iteration activations.

IMPORTANT: BDH uses shared parameters applied iteratively.
- Iteration 0 = First pass through shared encoder
- Iteration 11 = Twelfth pass through SAME encoder
- Specialization from residual accumulation, not parameter differences

See: TRANSFORMER_VS_BDH.md
"""
```

---

## Edge Cases to Handle Manually

### 1. CSS/Styling "layer" References
```python
# DON'T change these:
style={'zIndex': '100'}  # CSS z-layer
className="layer-container"  # CSS class
```

### 2. Plotly "layer" in technical sense
```python
# DON'T change:
fig.add_trace(..., layer="above")  # Plotly rendering layer
```

### 3. Context-specific uses
```python
# CHANGE with care:
"presentation layer" → Could mean UI layer (keep)
"data layer" → Could mean data access (keep)
"model layer" → Definitely change to "model iteration"
```

---

## Testing Plan

After replacements:

1. **Import Test**:
   ```bash
   python3 -c "from src.utils.dashboard import app; print('OK')"
   ```

2. **Syntax Test**:
   ```bash
   python3 -m py_compile src/utils/dashboard/**/*.py
   ```

3. **Dashboard Launch Test**:
   ```bash
   python3 -m src.utils.dashboard.app --port 8080
   # Should load without errors
   ```

4. **Visual Inspection**:
   - Check experiment_detail page
   - Verify labels say "Iteration" not "Layer"
   - Confirm tooltips are BDH-specific

5. **Functionality Test**:
   - Load an existing experiment
   - Check charts render
   - Verify no broken imports

---

## Implementation Steps (Recommended)

1. **Backup**:
   ```bash
   cp -r src/utils/dashboard src/utils/dashboard.backup_pre_terminology_fix
   ```

2. **Create replacement script**:
   ```bash
   # See scripts/fix_terminology.sh (to be created)
   ```

3. **Run replacements**:
   ```bash
   # Automated pass
   ./scripts/fix_terminology.sh
   ```

4. **Manual review**:
   - Check each changed file
   - Add BDH-specific comments
   - Fix any broken references

5. **Test**:
   - Run all tests above
   - Launch dashboard
   - Verify one experiment loads correctly

6. **Commit**:
   ```bash
   git add src/utils/dashboard/
   git commit -m "fix: Replace Transformer 'layer' terminology with BDH 'iteration' terminology

   - Renamed layer_viz.py → iteration_viz.py
   - Updated all UI labels: Layer N → Iteration N
   - Added clarifying comments about shared parameters
   - Fixed tooltips to explain BDH architecture

   See: TRANSFORMER_VS_BDH.md for architectural context"
   ```

---

## Estimated Time

- **Automated replacements**: 30 minutes (script creation + execution)
- **Manual review & fixes**: 2-3 hours
- **Testing**: 1 hour
- **Total**: 3-4 hours

---

## Next Steps After Phase 1

Once terminology is fixed:

- **Phase 2**: Iteration-depth specialization visualizations
- **Phase 3**: Hebbian state evolution tracking
- **Phase 4**: Updated architecture diagrams
- **Phase 5**: Educational tooltips and help sections

---

**Decision needed**: Which approach (A/B/C) should we use?
