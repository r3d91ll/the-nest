# Layer 0 Primitive Constraint - "Brainstem Architecture"

**Date**: 2025-11-03
**Hypothesis**: Architectural constraint at Layer 0 + Hierarchical pedagogy → Natural compositional emergence

## The Core Idea

Just as all human cognition must flow through the brainstem before reaching the cortex, we constrain **Layer 0 ONLY** to force all information through a narrow primitive bottleneck. Upper layers remain unconstrained, allowing pedagogy to guide natural compositional structure.

## Architecture

### Layer 0: The Brainstem (CONSTRAINED)
- **256 neurons** positioned dead-center of each head's neuron space
- **Location**: Middle 256 of 8,192 neurons per head
  - Center start: (8192 - 256) / 2 = 3,968
  - Center end: 3,968 + 256 = 4,224
- **Purpose**: ALL information must decompose to these 256 character primitives
- **Immutable**: Cannot be bypassed, hardwired constraint

### Layers 1-15: The Cortex (UNCONSTRAINED)
- Full 131,072 neurons available (16 heads × 8,192 neurons)
- No architectural constraints
- Pedagogy creates hierarchy:
  - Hierarchical compositor dataloader
  - L0 (256 chars) → L1 (syllables) → L2 (vocabulary) → L3+ (concepts)

## Why This Works

### Information Flow
```
Input token
    ↓
Embedding (1024D)
    ↓
Layer 0: Must pass through 256 center neurons (FORCED)
    ↓
Layer 1+: Can use all neurons, but build on L0 (PEDAGOGICAL)
    ↓
Output
```

### Capacity Growth
- **Layer 0**: 256 primitives (0.2% of neurons)
- **Layer 1**: 256² = 65,536 potential compositions (~50% capacity)
- **Layer 2+**: Full 131k neurons (100% capacity)

The tree grows: tight trunk → spreading branches → full canopy

## Implementation

```python
# In bdh.py, forward() loop:

for level in range(C.n_layer):
    x_latent = x @ self.encoder
    x_sparse = F.relu(x_latent)  # B, nh, T, N

    if level == 0:
        # BRAINSTEM CONSTRAINT: Only activate center 256 neurons
        N_per_head = N  # 8192 neurons per head
        center_start = (N_per_head - 256) // 2  # 3968
        center_end = center_start + 256         # 4224

        # Mask: only center 256 can activate
        mask = torch.zeros_like(x_sparse)
        mask[..., center_start:center_end] = 1.0
        x_sparse = x_sparse * mask

    # Layers 1+: No constraints, proceed normally
    yKV = self.attn(Q=x_sparse, K=x_sparse, V=x)
    # ... rest of layer
```

## Expected Outcomes

### Visualization Changes
- **Before**: Layer 0 somewhat clustered, but diffuse
- **After**: Layer 0 tight trunk at center, upper layers spread naturally

### Training Dynamics
- **Hypothesis 1**: Model learns stronger compositional decomposition
- **Hypothesis 2**: Better sparse representations in upper layers
- **Hypothesis 3**: Clearer hierarchical structure: trunk → branches → canopy

## Future Extensions

### Multi-Language Support
When adding Arabic primitives:
```
1024D Neuron Space per Head:
[  Future  ] [English: 256] [Arabic: 256] [  Future  ]
   0-3967      3968-4223      4224-4479      4480-8191
                  🌳             🌴
              (Tree 1)       (Tree 2)
```

Each language gets its own primitive allocation:
- **Layer 0**: Separate roots (English 3968-4223, Arabic 4224-4479)
- **Layer 1+**: Trees grow independently, then intertwine at semantic convergence
- **Shared concepts** (algebra, algorithm): Dual ancestry, converge at Layer 2+

### Layer-Specific Capacity
Each layer has primitive allocation budget:
- **Layer 0**: ~4 writing systems (1024D embedding / 256 per system)
- **Layer 1**: ~10-15 languages (131k neurons, ~10k syllables per language)
- **Layer 2**: Several knowledge domains (general vocab, medical, physics, etc.)
- **Layer 3+**: Largest capacity for concept primitives

## Neuroscience Parallel

| Brain Region | BDH Layer | Constraint | Function |
|--------------|-----------|------------|----------|
| Brainstem | Layer 0 | HARD (256 neurons) | Primitives, reflexes, autonomic |
| Thalamus | Layer 1 | Soft (pedagogy) | Sensory relay, syllables |
| Cortex | Layer 2+ | None | Higher cognition, composition |

Just as you cannot bypass the brainstem in human cognition, the model cannot bypass Layer 0 primitives.

## Success Criteria

1. **Layer 0 visualization**: Tight cluster at center (256 neurons only)
2. **Layer 1+ visualization**: Natural spreading from center
3. **Convergence**: Maintains 90% convergence target
4. **Sparsity**: Lower activation density than unconstrained baseline

## Related Documents
- `hierarchical_compositor_dataloader.py`: Pedagogical pressure
- `experiments/phase3_text_only_control/README.md`: Experiment design
- `bdh.py`: Architecture implementation
