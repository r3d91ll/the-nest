# BDH Classic - 10M Parameter Reference Experiment

**Purpose:** Reference implementation mirroring the original [pathwaycom/bdh](https://github.com/pathwaycom/bdh) training setup.

## Experiment Design

### Hypothesis
BDH with byte-level encoding can learn meaningful character-level patterns on Shakespeare text, demonstrating the architecture's language modeling capabilities.

### Configuration

| Parameter | Value | Notes |
|-----------|-------|-------|
| n_layer | 6 | Iterations through shared parameters |
| n_embd | 192 | Embedding dimension |
| n_head | 4 | Attention heads |
| mlp_multiplier | 96 | Latent dimension multiplier |
| vocab_size | 256 | Byte-level (original BDH) |
| **Total Params** | ~10.7M | Scaled down from 25M default |

### Training

| Parameter | Value |
|-----------|-------|
| Dataset | Tiny Shakespeare (~1.1MB) |
| Block size | 512 |
| Batch size | 32 |
| Learning rate | 1e-3 |
| Weight decay | 0.1 |
| Max iterations | 3000 |
| Optimizer | AdamW |

### Dataset
- **Source:** [Karpathy's char-rnn](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare)
- **Content:** Complete works of Shakespeare
- **Size:** 1,115,394 bytes
- **Split:** 90% train, 10% validation

## Expected Outcomes

1. **Loss convergence:** Training loss should decrease from ~5.5 to ~1.5-2.0
2. **Coherent generation:** Model should produce Shakespeare-like text
3. **Hebbian dynamics:** Activation rates should stabilize around 20-40%

## Running the Experiment

```bash
cd /home/todd/olympus/models/BDH
source venv/bin/activate

# Run training
python experiments/bdh_classic_10m/code/train.py

# Monitor with dashboard
python -m dashboard.app --port 8080
```

## Comparison

This experiment serves as the baseline for comparing against:
- `bdh_tokenized_10m/` - Same setup with BPE tokenization

## References

- [BDH Paper (arXiv:2509.26507)](https://arxiv.org/abs/2509.26507)
- [Official pathwaycom/bdh](https://github.com/pathwaycom/bdh)
