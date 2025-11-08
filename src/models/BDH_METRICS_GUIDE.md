# BDH Metrics Collection Guide

## Overview

The `bdh_metrics.py` module provides comprehensive logging of BDH architecture-specific metrics during training. These metrics validate the paper's claims and track Hebbian learning dynamics.

---

## Quick Start

```python
from bdh_metrics import BDHMetricsLogger, log_bdh_metrics

# Initialize logger
metrics_logger = BDHMetricsLogger(
    log_dir=Path("../runs/my_run"),
    experiment_name="bdh_1b_phase2"
)

# In training loop
for iteration in range(max_iters):
    # Forward pass
    logits, loss = model(inputs, targets)

    # Every 100 iterations, log BDH metrics
    if iteration % 100 == 0:
        with torch.no_grad():
            # Need to capture xy_sparse from model
            # See "Model Instrumentation" section below
            xy_sparse = model.get_hebbian_activations(inputs)
            embeddings = model.embed(inputs)

            log_bdh_metrics(
                logger=metrics_logger,
                iteration=iteration,
                phase=current_phase,
                xy_sparse=xy_sparse,
                embeddings=embeddings,
                loss=loss.item()
            )

# Close logger
metrics_logger.close()
```

---

## Metrics Tracked

### 1. Hebbian Synapse Sparsity

**What:** Percentage of neurons co-activating in Hebbian mechanism

**Formula:** `(xy_sparse != 0).mean() * 100`

**Target:** 4-5%

**Interpretation:**
- **4-5%**: ✅ Optimal (paper specification)
- **<2%**: ⚠️ Too sparse, not learning enough patterns
- **>10%**: ⚠️ Too dense, not selective enough

**Logged as:** `hebbian_sparsity_pct`

**Example:**
```json
{
  "iteration": 1000,
  "hebbian_sparsity_pct": 4.5,
  "status": "optimal"
}
```

---

### 2. D_eff (Effective Dimensionality)

**What:** Number of dimensions carrying meaningful information (via PCA)

**Formula:** Number of PCA components needed for 95% variance

**Targets:**
- **Absolute:** ≥20 for 256-dim embeddings
- **Ratio:** ≥8% (D_eff / embedding_dim)

**Interpretation:**
- **>80% ratio**: ✅ Exceptional (your BDH results)
- **>30% ratio**: ✅ Good
- **8-30% ratio**: ⚠️ Acceptable
- **<8% ratio**: ❌ Dimensional collapse

**Logged as:** `D_eff`, `D_eff_ratio`

**Example:**
```json
{
  "iteration": 1000,
  "D_eff": 205,
  "D_eff_ratio": 0.80,
  "status": "exceptional"
}
```

---

### 3. β (Dimensional Collapse Indicator)

**What:** Rate of eigenvalue decay (lower = better information preservation)

**Formula:** `log10(λ_max / λ_min)` for top 10% eigenvalues

**Targets:**
- **<2.0**: ✅ Good
- **2.0-2.5**: ⚠️ Acceptable
- **>2.5**: ❌ Significant collapse

**Interpretation:**
- **0.05-0.22**: ✅ Exceptional (your BDH results)
- **<1.0**: ✅ Excellent
- **1.0-2.0**: ✅ Good
- **>2.5**: ❌ Information bottleneck

**Logged as:** `beta_collapse`

**Example:**
```json
{
  "iteration": 1000,
  "beta_collapse": 0.15,
  "status": "exceptional"
}
```

---

### 4. Layer Activation Patterns

**What:** Which layers show peak Hebbian activation (task-layer specialization)

**Logged as:**
- `layer_0_activation`, `layer_1_activation`, ..., `layer_N_activation`
- `dominant_layer`
- `dominant_value`
- `activation_spread`

**Expected Patterns:**
| Task Type | Expected Dominant Layer | Interpretation |
|-----------|------------------------|----------------|
| Simple arithmetic | Layer 0-1 | Primitive operations |
| Text (Shakespeare) | Layer 1-2 | Surface patterns |
| Math word problems | Layer 3-4 | Abstract reasoning |
| Complex reasoning (ARC) | Layer 5-6 | Deepest abstractions |

**Example:**
```json
{
  "iteration": 1000,
  "layer_0_activation": 15.2,
  "layer_1_activation": 89.4,
  "layer_2_activation": 45.1,
  "dominant_layer": 1,
  "dominant_value": 89.4,
  "activation_spread": 25.3
}
```

**Interpretation:**
- Low spread (all layers similar): Task doesn't engage hierarchical processing
- High spread with clear peak: Task engages specific abstraction level
- Peak at Layer 0: Primitive-level task
- Peak at Layer 5-6: Complex reasoning task

---

### 5. Dominant Neurons

**What:** Which specific neurons handle most processing

**Logged as:** `dominant_neurons` (list of top 5)

**Example:**
```json
{
  "iteration": 1000,
  "dominant_neurons": [
    {"layer": 1, "head": 2, "neuron": 1763, "count": 450, "percentage": 65.5},
    {"layer": 1, "head": 1, "neuron": 892, "count": 120, "percentage": 17.4},
    {"layer": 0, "head": 3, "neuron": 42, "count": 80, "percentage": 11.6}
  ]
}
```

**Interpretation:**
- High percentage (>50%): Single neuron dominates (strong specialization)
- Distributed (<20% each): Processing spread across many neurons
- Can correlate with input features (e.g., neuron 1763 fires on newlines)

---

### 6. Foundation Layer Analysis

**What:** Activation in layers below dominant layer

**Logged as:**
- `foundation_strength`
- `foundation_to_peak_ratio`

**Interpretation:**
- **Ratio 0.3-0.7**: ✅ Good foundation support
- **Ratio <0.2**: ⚠️ Weak foundation (may struggle with complexity)
- **Ratio >0.9**: ⚠️ Foundation too strong (peak layer not dominant enough)

**Example:**
```json
{
  "iteration": 1000,
  "foundation_strength": 35.2,
  "peak_strength": 89.4,
  "foundation_to_peak_ratio": 0.39,
  "status": "healthy_foundation"
}
```

---

## Model Instrumentation

To log BDH metrics, your training script needs access to internal model state. Here's how:

### Option 1: Modify `bdh.py` to Store State

Add to `BDH.forward()`:

```python
def forward(self, idx, targets=None):
    # ... existing code ...

    # Store Hebbian activations for metrics
    if hasattr(self, 'store_metrics') and self.store_metrics:
        self.last_xy_sparse = []

    for level in range(C.n_layer):
        # ... existing code ...

        xy_sparse = x_sparse * y_sparse  # Hebbian co-activation

        # Store for metrics
        if hasattr(self, 'store_metrics') and self.store_metrics:
            self.last_xy_sparse.append(xy_sparse.detach().cpu())

    # ... rest of forward pass ...
```

Then in training loop:

```python
# Enable metric storage
model.store_metrics = True

# Forward pass
logits, loss = model(inputs, targets)

# Get stored activations
if hasattr(model, 'last_xy_sparse') and len(model.last_xy_sparse) > 0:
    xy_sparse = torch.stack(model.last_xy_sparse, dim=1)  # (B, n_layers, ...)
```

### Option 2: Use Hooks (Cleaner)

```python
import torch

# Hook to capture xy_sparse
hebbian_activations = []

def capture_hebbian_hook(module, input, output):
    # Assuming output is xy_sparse
    hebbian_activations.append(output.detach().cpu())

# Register hooks on each layer
hooks = []
for layer_idx in range(model.config.n_layer):
    # This depends on your model structure
    # You need to identify where xy_sparse is computed
    hook = model.layers[layer_idx].register_forward_hook(capture_hebbian_hook)
    hooks.append(hook)

# After forward pass
logits, loss = model(inputs, targets)
xy_sparse = torch.stack(hebbian_activations, dim=1)
hebbian_activations.clear()

# Remove hooks when done
for hook in hooks:
    hook.remove()
```

### Option 3: Instrumented BDH (Recommended)

Create `bdh_instrumented.py` (separate from main `bdh.py`):

```python
from bdh import BDH as BaseBDH

class InstrumentedBDH(BaseBDH):
    """BDH model with metric collection."""

    def __init__(self, config):
        super().__init__(config)
        self.collect_metrics = False
        self.hebbian_activations = []

    def forward(self, idx, targets=None):
        if self.collect_metrics:
            self.hebbian_activations.clear()

        # Call parent forward with instrumentation
        # ... (same as base, but store xy_sparse if collect_metrics is True)

        return logits, loss

    def get_hebbian_activations(self, idx):
        """Run forward pass and return Hebbian activations."""
        self.collect_metrics = True
        self(idx)
        self.collect_metrics = False

        if len(self.hebbian_activations) > 0:
            return torch.stack(self.hebbian_activations, dim=1)
        return None
```

---

## Logging Frequency

**Recommendations:**

| Phase | Iteration Range | Log Every N Iters | Reason |
|-------|----------------|-------------------|--------|
| Phase 2 | 0-7,499 | 100 | Track primitive locking |
| Phase 3 | 7,500-14,999 | 200 | Monitor catastrophic forgetting |
| Phase 4 | 15,000-22,499 | 500 | Stable, less frequent needed |
| Phase 5 | 22,500-32,499 | 500 | Focus on final performance |

**Special logging points:**
- **Last 100 iterations of Phase 2**: Every 10 iters (dense sampling before preamble drop)
- **First 500 iterations of Phase 3**: Every 50 iters (critical forgetting test)
- **Domain switches**: Every 50 iters around transition (iterations 7,500-7,600, etc.)

---

## Output Format

Metrics are logged as JSON Lines (`.jsonl`):

```json
{"iteration": 0, "phase": 2, "hebbian_sparsity_pct": 3.2, "D_eff": 180, ...}
{"iteration": 100, "phase": 2, "hebbian_sparsity_pct": 4.1, "D_eff": 195, ...}
{"iteration": 200, "phase": 2, "hebbian_sparsity_pct": 4.5, "D_eff": 205, ...}
```

**Benefits of JSON Lines:**
- ✅ One metric entry per line
- ✅ Easy to parse (line-by-line streaming)
- ✅ Append-safe (no need to rewrite entire file)
- ✅ Compatible with dashboard (read and plot in real-time)

---

## Dashboard Integration (Future)

The log file format is designed for easy dashboard integration:

```python
# In dashboard (pseudo-code)
import json

def load_bdh_metrics(metrics_file):
    metrics = []
    with open(metrics_file, 'r') as f:
        for line in f:
            metrics.append(json.loads(line))
    return metrics

# Plot hebbian sparsity over time
metrics = load_bdh_metrics("bdh_metrics.jsonl")
iterations = [m['iteration'] for m in metrics]
sparsity = [m['hebbian_sparsity_pct'] for m in metrics]

plt.plot(iterations, sparsity)
plt.axhline(y=4.5, color='g', linestyle='--', label='Target')
plt.title("Hebbian Sparsity Over Training")
```

---

## Validation Checklist

### After Phase 2 (Elementary)

Check `bdh_metrics.jsonl` for last Phase 2 iteration (iter 7,499):

- [ ] `hebbian_sparsity_pct`: 4.0-5.0%
- [ ] `D_eff_ratio`: >0.30 (preferably >0.50)
- [ ] `beta_collapse`: <2.0
- [ ] `dominant_layer`: 0-2 (primitive/arithmetic tasks)
- [ ] Foundation strong: `foundation_to_peak_ratio`: 0.3-0.7

### After Phase 3 (Middle School)

Check first Phase 3 iteration (iter 7,500) and iter 10,000:

- [ ] `hebbian_sparsity_pct`: Still 4.0-5.0% (should not degrade)
- [ ] `D_eff_ratio`: Still >0.30
- [ ] `beta_collapse`: Still <2.0
- [ ] `dominant_layer`: 2-4 (algebra/CS tasks)
- [ ] **Critical:** Metrics should NOT show catastrophic forgetting

### After Phase 4-5

- [ ] All metrics remain stable
- [ ] `dominant_layer` increases with task complexity
- [ ] No degradation in foundation metrics

---

## Troubleshooting

### Issue: `hebbian_sparsity_pct` drops below 2%

**Cause:** Model not activating enough neurons (under-trained or wrong hyperparameters)

**Fix:**
- Check learning rate (may be too low)
- Verify Hebbian mechanism is working (inspect `xy_sparse` values)
- Ensure dropout isn't too aggressive

### Issue: `D_eff_ratio` drops below 8%

**Cause:** Dimensional collapse (information compressed into few dimensions)

**Fix:**
- Increase model width (more embedding dimensions)
- Reduce learning rate
- Check for vanishing gradients

### Issue: `dominant_layer` doesn't change with task complexity

**Cause:** Model not specializing layers by task complexity

**Fix:**
- Verify curriculum is working (check data loading)
- Increase model depth (more layers for hierarchy)
- Check that different domains are actually different

### Issue: Metrics show catastrophic forgetting at Phase 3

**Symptom:** `hebbian_sparsity_pct` or `D_eff_ratio` drops significantly after Phase 2

**Cause:** Primitives not locked (insufficient Phase 2 training)

**Fix:**
- Extend Phase 2 (more iterations)
- Verify preamble is being prepended correctly
- Check that arithmetic tasks are diverse enough

---

## Example Training Script Integration

```python
#!/usr/bin/env python3
import torch
from pathlib import Path
from bdh import BDH, BDHConfig
from bdh_metrics import BDHMetricsLogger, log_bdh_metrics

# Setup
OUTPUT_DIR = Path("../runs/my_run")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Model
config = BDHConfig(n_layer=12, n_embd=1200, n_head=8)
model = BDH(config).to(device)

# Metrics logger
metrics_logger = BDHMetricsLogger(
    log_dir=OUTPUT_DIR,
    experiment_name="bdh_1b"
)

# Training loop
for iteration in range(32500):
    # Determine current phase
    if iteration < 7500:
        phase = 2
    elif iteration < 15000:
        phase = 3
    elif iteration < 22500:
        phase = 4
    else:
        phase = 5

    # Load data
    inputs, targets = load_data(iteration)
    inputs = inputs.to(device)
    targets = targets.to(device)

    # Forward pass
    logits, loss = model(inputs, targets)

    # Backward pass
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # Log BDH metrics (every 100 iterations)
    if iteration % 100 == 0:
        with torch.no_grad():
            # Get Hebbian activations
            # (Requires model instrumentation - see above)
            xy_sparse = model.get_hebbian_activations(inputs)

            # Get embeddings
            embeddings = model.embed(inputs)

            # Log metrics
            log_bdh_metrics(
                logger=metrics_logger,
                iteration=iteration,
                phase=phase,
                xy_sparse=xy_sparse,
                embeddings=embeddings,
                loss=loss.item()
            )

            print(f"Iteration {iteration}: Loss {loss.item():.4f}")

# Close logger
metrics_logger.close()
print(f"BDH metrics saved to: {OUTPUT_DIR}/bdh_metrics.jsonl")
```

---

## Summary

The BDH metrics system provides:

1. **Validation**: Confirms paper claims (4-5% sparsity, high D_eff, low β)
2. **Monitoring**: Tracks Hebbian learning dynamics over training
3. **Debugging**: Identifies issues (collapse, forgetting, under-training)
4. **Analysis**: Enables post-hoc investigation of layer specialization
5. **Dashboard Integration**: JSON Lines format for real-time plotting

**All metrics logged to:** `runs/EXPERIMENT_NAME/bdh_metrics.jsonl`

**Next steps:**
1. Instrument model to capture `xy_sparse` (see "Model Instrumentation")
2. Integrate metrics logging into training script
3. Run training and validate metrics match targets
4. (Future) Build dashboard visualizations for real-time monitoring
