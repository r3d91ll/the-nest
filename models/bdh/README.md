# BDH - Baby Dragon Hatchling

**A post-transformer neural architecture with Hebbian learning for investigating layer specialization and biological plausibility.**

## Paper Reference

**"The Dragon Hatchling: The Missing Link between the Transformer and Models of the Brain"**
- Authors: A. Kosowski, P. Uznański, J. Chorowski, Z. Stamirowska, M. Bartoszkiewicz
- Paper: [arXiv:2509.26507](https://arxiv.org/abs/2509.26507)
- Official Implementation: [github.com/pathwaycom/bdh](https://github.com/pathwaycom/bdh)

## Architecture Overview

BDH is a scale-free, locally interacting network of neurons that couples strong theoretical foundations and inherent interpretability without sacrificing Transformer-like performance.

### Key Innovations

1. **Hebbian Learning**: Working memory relies on synaptic plasticity with Hebbian learning (`xy_sparse = x_sparse * y_sparse`)
2. **Sparse Activations**: ReLU gating creates sparse, interpretable representations
3. **Shared Parameters**: Unlike Transformers, BDH uses the SAME encoder/decoder across all iterations (like layers of paint, not cake)
4. **Biologically Plausible**: Integrate-and-fire thresholding mimics biological neurons

### Architecture Diagram

```
Input → Embedding → [LayerNorm] → Iterate n_layer times:
                                   │
                                   ├── x_latent = x @ encoder
                                   ├── x_sparse = ReLU(x_latent)     # Sparse activation
                                   │
                                   ├── Attention(Q=x_sparse, K=x_sparse, V=x)
                                   ├── yKV = LayerNorm(attention_output)
                                   │
                                   ├── y_latent = yKV @ encoder_v
                                   ├── y_sparse = ReLU(y_latent)     # Sparse activation
                                   │
                                   ├── xy_sparse = x_sparse * y_sparse  # HEBBIAN LEARNING
                                   ├── yMLP = xy_sparse @ decoder
                                   │
                                   └── x = LayerNorm(x + LayerNorm(yMLP))  # Residual
                                   │
                                   ↓
                              logits = x @ lm_head
```

### Default Configuration (pathwaycom/bdh)

```python
@dataclasses.dataclass
class BDHConfig:
    n_layer: int = 6              # Number of iterations through shared parameters
    n_embd: int = 256             # Embedding dimension
    dropout: float = 0.1          # Dropout rate
    n_head: int = 4               # Number of attention heads
    mlp_internal_dim_multiplier: int = 128  # Latent dimension multiplier
    vocab_size: int = 256         # Byte-level vocabulary (0-255)
```

**Parameter Count Formula:**
```
N = mlp_internal_dim_multiplier * n_embd / n_head  # Latent dim per head

Parameters:
- embed:      vocab_size × n_embd
- encoder:    n_head × n_embd × N
- encoder_v:  n_head × n_embd × N
- decoder:    (n_head × N) × n_embd
- lm_head:    n_embd × vocab_size
```

With defaults: ~25.3M parameters

## Tokenization Options

BDH supports two tokenization approaches:

### 1. Byte-Level (Original)

The original BDH uses byte-level encoding with a 256-token vocabulary. Every character maps directly to its ASCII/UTF-8 byte value.

**Advantages:**
- Simple, no tokenizer training needed
- Works with any text
- Exact character-level modeling

**Limitations:**
- Inefficient sequence lengths (1 byte = 1 token)
- Scaling issues: 10B params would require ~5,000D embeddings
- No subword awareness

### 2. BPE Tokenization (Extended)

We've added BPE tokenization support for scaling experiments.

**Configuration:**
- Vocabulary: 32,000 tokens
- Type: Byte-Pair Encoding (Hugging Face tokenizers)
- Special tokens: `<pad>`, `<unk>`, `<bos>`, `<eos>`

**Advantages:**
- 3-4× sequence compression
- Subword awareness (morphological structure)
- Enables scaling to 1B+ parameters with reasonable embedding sizes

**Trade-offs:**
- Tokenizer must be trained on target corpus
- Slightly more complex pipeline
- Different semantic granularity

See `src/bdh_tokenizers/` for tokenizer infrastructure.

## Example Experiments

Two reference experiments are provided in `experiments/`:

### 1. BDH Classic (Byte-Level)

**Location:** `experiments/bdh_classic_10m/`

Mirrors the original pathwaycom/bdh training setup:
- **Dataset:** Tiny Shakespeare (Project Gutenberg)
- **Tokenization:** Byte-level (vocab_size=256)
- **Parameters:** ~10M
- **Config:** n_embd=192, n_layer=6, n_head=4, multiplier=96

### 2. BDH Tokenized

**Location:** `experiments/bdh_tokenized_10m/`

Same experiment with BPE tokenization:
- **Dataset:** Tiny Shakespeare (Project Gutenberg)
- **Tokenization:** BPE (vocab_size=32000)
- **Parameters:** ~10M
- **Config:** n_embd=128, n_layer=6, n_head=4, multiplier=64

## Training Reference

From the original pathwaycom/bdh:

```python
# Hyperparameters
block_size = 512      # Context length
batch_size = 32       # Batch size
max_iters = 3000      # Training iterations
learning_rate = 1e-3  # Learning rate
weight_decay = 0.1    # Weight decay

# Optimizer
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate,
    weight_decay=weight_decay
)
```

## Key Differences from Transformers

| Aspect | Transformer | BDH |
|--------|-------------|-----|
| Layer structure | N separate layers with unique weights | 1 shared structure, iterated N times |
| Attention | Q, K, V projections | Sparse Q=K, separate V path |
| Non-linearity | GELU in FFN | ReLU gating (sparse) |
| Memory | KV-cache | Hebbian synaptic state |
| Interpretation | "Layer 3" = 3rd unique layer | "Iteration 3" = 3rd pass through shared params |

**Critical Mental Model:** BDH iteratively refines representations through the SAME transformation, building complexity through residual accumulation and Hebbian strengthening. It is a recurrent dynamical system, not a feed-forward pipeline.

## Files in This Directory

```
models/bdh/
├── README.md                    # This file
├── __init__.py                  # Package exports (BDH, BDHConfig)
├── model.py                     # Core BDH model implementation
├── bdh_instrumented.py          # BDH with internal state capture
├── bdh_metrics.py               # Hebbian metrics tracking
├── layer_metrics.py             # Per-iteration metric analysis
├── linguistic_laws.py           # Zipf's law validation
└── progressive_linguistic_testing.py  # Language emergence tests
```

## Research Focus

This implementation extends the original BDH for investigating:

1. **Task Complexity-Layer Specialization**: Do different task complexities activate different iterations?
2. **Tokenization Impact**: How does BPE vs byte-level affect Hebbian learning dynamics?
3. **Scaling Properties**: Can BDH scale effectively with tokenization?
4. **Interpretability**: Can we trace specific computations through the Hebbian pathway?

## Usage

```python
from models.bdh import BDH, BDHConfig

# Create model
config = BDHConfig(
    n_layer=6,
    n_embd=256,
    n_head=4,
    vocab_size=256,
    mlp_internal_dim_multiplier=128
)
model = BDH(config)

# Forward pass
logits, loss = model(input_ids, targets=target_ids)

# Forward with Hebbian statistics
logits, loss, hebbian_stats = model(
    input_ids,
    targets=target_ids,
    return_hebbian_stats=True
)
# hebbian_stats contains: x_activation_rate, y_activation_rate, xy_sparse_magnitude

# Generation
generated = model.generate(
    input_ids,
    max_new_tokens=100,
    temperature=0.8,
    top_k=40
)
```

## References

- [The Dragon Hatchling Paper (arXiv:2509.26507)](https://arxiv.org/abs/2509.26507)
- [Official pathwaycom/bdh Repository](https://github.com/pathwaycom/bdh)
- [Hugging Face Paper Page](https://huggingface.co/papers/2509.26507)
- [Pathway Research Blog](https://pathway.com/research/bdh)
