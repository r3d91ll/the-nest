# BDH Tokenized - 10M Parameter Experiment

**Purpose:** Evaluate BDH with BPE tokenization vs byte-level encoding.

## Experiment Design

### Hypothesis
BPE tokenization enables BDH to learn at subword granularity, potentially improving:
1. Sequence efficiency (3-4x compression)
2. Semantic coherence in generation
3. Scalability to larger models

### Configuration

| Parameter | Value | Notes |
|-----------|-------|-------|
| n_layer | 6 | Iterations through shared parameters |
| n_embd | 128 | Smaller due to larger vocab embedding |
| n_head | 4 | Attention heads |
| mlp_multiplier | 64 | Latent dimension multiplier |
| vocab_size | 32000 | BPE tokenization |
| **Total Params** | ~10.5M | Embedding-heavy due to 32K vocab |

### Training

| Parameter | Value |
|-----------|-------|
| Dataset | Tiny Shakespeare (~1.1MB) |
| Block size | 256 | Shorter due to compression |
| Batch size | 32 |
| Learning rate | 1e-3 |
| Weight decay | 0.1 |
| Max iterations | 3000 |
| Optimizer | AdamW |

### Dataset
- **Source:** [Karpathy's char-rnn](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare)
- **Tokenizer:** BPE trained on Shakespeare corpus
- **Effective tokens:** ~280K (vs 1.1M bytes)
- **Split:** 90% train, 10% validation

## Expected Outcomes

1. **Faster convergence:** Shorter sequences = more content per batch
2. **Different Hebbian dynamics:** Subword tokens may activate differently
3. **More coherent generation:** Word-level patterns vs character-level

## Tokenizer Setup

This experiment trains a small BPE tokenizer on the Shakespeare corpus:

```bash
# Train tokenizer (automatic during first run)
# Or manually:
python -c "
from experiments.bdh_tokenized_10m.code.tokenizer import train_tokenizer
train_tokenizer()
"
```

## Running the Experiment

```bash
cd /home/todd/olympus/models/BDH
source venv/bin/activate

# Run training
python experiments/bdh_tokenized_10m/code/train.py

# Monitor with dashboard
python -m dashboard.app --port 8080
```

## Comparison

Compare against `bdh_classic_10m/` to evaluate:
- Loss convergence rate
- Generation quality
- Hebbian activation patterns
- Parameter efficiency

## Trade-offs

| Aspect | Byte-Level | BPE |
|--------|------------|-----|
| Vocabulary | 256 | 32,000 |
| Embedding params | 49K (192×256) | 4.1M (128×32000) |
| Core params | 10.6M | 6.4M |
| Sequence length | 1.1M tokens | ~280K tokens |
| Granularity | Character | Subword |

## References

- [BDH Paper (arXiv:2509.26507)](https://arxiv.org/abs/2509.26507)
- [BPE Paper (arXiv:1508.07909)](https://arxiv.org/abs/1508.07909)
- [Hugging Face Tokenizers](https://github.com/huggingface/tokenizers)
