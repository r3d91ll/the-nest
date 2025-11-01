# Unified Layer Activation Analysis
## Comparative Analysis Across All Benchmarks

**Analysis Date**: 2025-10-31
**Methodology**: Shakespeare baseline (InstrumentedBDH.get_sparsity_stats)
**Batches Analyzed**: 10 per benchmark

---

## Executive Summary

| Benchmark | Dominant Layer | Max Activation | Overall Sparsity |
|-----------|----------------|----------------|------------------|
| Shakespeare (Natural Language) | Layer 1 | 15.12 | 0.226 |
| ARC (Abstract Reasoning) | Layer 5 | 21.70 | 0.200 |
| MATH 2K Plastic (74%) | Layer 1 | 15.16 | 0.199 |
| MATH Convergence (74.3%) | Layer 4 | 15.34 | 0.204 |

---

## Shakespeare (Natural Language)

**Dominant Layer**: 1
**Max Activation**: 15.12
**Overall Sparsity**: 0.226
**Overall Mean Activation**: 0.2145

### Layer Activation Pattern

```
Layer 0: max= 12.76, mean=0.2057, sparsity=0.194
Layer 1: max= 15.12, mean=0.2170, sparsity=0.208  ← STRONGEST
Layer 2: max= 13.79, mean=0.2134, sparsity=0.229
Layer 3: max= 14.06, mean=0.2128, sparsity=0.240
Layer 4: max= 14.27, mean=0.2160, sparsity=0.245
Layer 5: max= 14.70, mean=0.2219, sparsity=0.242
```

### Detailed Layer Statistics

| Layer | Sparsity | Mean Activation | Max Activation | Hebbian Sparsity |
|-------|----------|-----------------|----------------|------------------|
| Layer 0 | 0.194 | 0.2057 | 12.76 | 0.036 |
| Layer 1 | 0.208 | 0.2170 | 15.12 | 0.042 |
| Layer 2 | 0.229 | 0.2134 | 13.79 | 0.048 |
| Layer 3 | 0.240 | 0.2128 | 14.06 | 0.050 |
| Layer 4 | 0.245 | 0.2160 | 14.27 | 0.050 |
| Layer 5 | 0.242 | 0.2219 | 14.70 | 0.050 |

---

## ARC (Abstract Reasoning)

**Dominant Layer**: 5
**Max Activation**: 21.70
**Overall Sparsity**: 0.200
**Overall Mean Activation**: 0.2198

### Layer Activation Pattern

```
Layer 0: max= 13.48, mean=0.2190, sparsity=0.213
Layer 1: max= 15.04, mean=0.2281, sparsity=0.189
Layer 2: max= 16.01, mean=0.2285, sparsity=0.188
Layer 3: max= 17.72, mean=0.2226, sparsity=0.196
Layer 4: max= 19.91, mean=0.2125, sparsity=0.205
Layer 5: max= 21.70, mean=0.2084, sparsity=0.212  ← STRONGEST
```

### Detailed Layer Statistics

| Layer | Sparsity | Mean Activation | Max Activation | Hebbian Sparsity |
|-------|----------|-----------------|----------------|------------------|
| Layer 0 | 0.213 | 0.2190 | 13.48 | 0.065 |
| Layer 1 | 0.189 | 0.2281 | 15.04 | 0.049 |
| Layer 2 | 0.188 | 0.2285 | 16.01 | 0.045 |
| Layer 3 | 0.196 | 0.2226 | 17.72 | 0.046 |
| Layer 4 | 0.205 | 0.2125 | 19.91 | 0.048 |
| Layer 5 | 0.212 | 0.2084 | 21.70 | 0.049 |

---

## MATH 2K Plastic (74%)

**Dominant Layer**: 1
**Max Activation**: 15.16
**Overall Sparsity**: 0.199
**Overall Mean Activation**: 0.2364

### Layer Activation Pattern

```
Layer 0: max= 11.85, mean=0.2369, sparsity=0.179
Layer 1: max= 15.16, mean=0.2502, sparsity=0.173  ← STRONGEST
Layer 2: max= 14.30, mean=0.2411, sparsity=0.193
Layer 3: max= 14.27, mean=0.2327, sparsity=0.209
Layer 4: max= 14.21, mean=0.2287, sparsity=0.218
Layer 5: max= 14.04, mean=0.2288, sparsity=0.222
```

### Detailed Layer Statistics

| Layer | Sparsity | Mean Activation | Max Activation | Hebbian Sparsity |
|-------|----------|-----------------|----------------|------------------|
| Layer 0 | 0.179 | 0.2369 | 11.85 | 0.022 |
| Layer 1 | 0.173 | 0.2502 | 15.16 | 0.019 |
| Layer 2 | 0.193 | 0.2411 | 14.30 | 0.023 |
| Layer 3 | 0.209 | 0.2327 | 14.27 | 0.026 |
| Layer 4 | 0.218 | 0.2287 | 14.21 | 0.028 |
| Layer 5 | 0.222 | 0.2288 | 14.04 | 0.029 |

---

## MATH Convergence (74.3%)

**Dominant Layer**: 4
**Max Activation**: 15.34
**Overall Sparsity**: 0.204
**Overall Mean Activation**: 0.2316

### Layer Activation Pattern

```
Layer 0: max= 12.25, mean=0.2321, sparsity=0.188
Layer 1: max= 14.78, mean=0.2461, sparsity=0.177
Layer 2: max= 14.79, mean=0.2369, sparsity=0.198
Layer 3: max= 14.48, mean=0.2282, sparsity=0.213
Layer 4: max= 15.34, mean=0.2237, sparsity=0.222  ← STRONGEST
Layer 5: max= 15.15, mean=0.2229, sparsity=0.224
```

### Detailed Layer Statistics

| Layer | Sparsity | Mean Activation | Max Activation | Hebbian Sparsity |
|-------|----------|-----------------|----------------|------------------|
| Layer 0 | 0.188 | 0.2321 | 12.25 | 0.025 |
| Layer 1 | 0.177 | 0.2461 | 14.78 | 0.019 |
| Layer 2 | 0.198 | 0.2369 | 14.79 | 0.024 |
| Layer 3 | 0.213 | 0.2282 | 14.48 | 0.027 |
| Layer 4 | 0.222 | 0.2237 | 15.34 | 0.029 |
| Layer 5 | 0.224 | 0.2229 | 15.15 | 0.031 |

---

## Interpretation

### Task Complexity and Layer Depth Hypothesis

The dominant layer analysis reveals how different tasks utilize the model's depth:

**Layer 1 Dominant**:
- Shakespeare (Natural Language)
- MATH 2K Plastic (74%)

**Layer 4 Dominant**:
- MATH Convergence (74.3%)

**Layer 5 Dominant**:
- ARC (Abstract Reasoning)


### Observations

1. **Layer 1 tasks** (shallow processing): Typically require pattern matching and simple transformations
2. **Layer 5 tasks** (deep processing): Require abstract reasoning and complex transformations
3. **Activation magnitude**: Higher max activation suggests more specialized feature detection

---

**Report generated by unified_layer_analysis.py**
