# Multi-Domain Reasoning Engine - Implementation Plan

**Decision**: Option 2 - Fresh Training with Completely Mixed Dataset
**Date**: 2025-10-31

---

## Phase 1: Dataset Preparation

### Existing Datasets (Already Available)
- ✓ **ARC** - `training-datasets/arc/`
- ✓ **GSM8K** - `training-datasets/gsm8k/`
- ✓ **MATH** - `training-datasets/MATH/`

### Datasets to Download (Training - 20/80 split)
1. **ProntoQA** - Pure logical reasoning
   - Source: https://github.com/asaparov/prontoqa
   - Format: Premises + question → logical conclusion

2. **ETHICS** - Multi-dimensional moral reasoning
   - Source: https://github.com/hendrycks/ethics
   - Format: Scenarios → ethical judgment
   - Subsets: Justice, Deontology, Virtue, Utilitarianism, Commonsense

3. **LSAT** - Law school logical reasoning
   - Source: https://github.com/zhongwanjun/AR-LSAT (or similar)
   - Format: Passage + question → answer

4. **FOLIO** - First-order logic in natural language
   - Source: https://github.com/Yale-LILY/FOLIO
   - Format: Premises + conclusion → valid/invalid

5. **ReClor** - Reading comprehension with logic
   - Source: https://github.com/yuweihao/reclor
   - Format: Passage + question + options → answer

6. **HumanEval** - Code generation
   - Source: https://github.com/openai/human-eval
   - Format: Docstring + signature → complete function

7. **APPS** - Advanced programming problems
   - Source: https://github.com/hendrycks/apps
   - Format: Problem description → code solution
   - Split by difficulty: Introductory, Interview, Competition

### Reserved Datasets (Testing Only - 100% held out)
8. **MBPP** - Basic Python programming
9. **CodeContests** - Competitive programming
10. **BigCodeBench** - Complex code
11. **LogiQA 2.0** - Civil service logic
12. **AR-LSAT** - Analytical reasoning
13. **SCRUPLES** - Moral dilemmas
14. **EthicsMH** - Mental health ethics
15. **LogicBench** - Systematic inference

---

## Phase 2: Unified Data Format

### Challenge
Each benchmark has different formats:
- ARC: Visual patterns → grid transformations
- MATH: LaTeX equations → numerical answers
- HumanEval: Code context → Python functions
- ETHICS: Scenarios → categorical judgments
- ProntoQA: Logical premises → boolean conclusions

### Solution: Universal Format

**Design**: All benchmarks converted to text-to-text format (byte-level)

```python
# Unified format (stored as byte sequences)
{
    "benchmark": "MATH",           # Which benchmark this is from
    "problem_id": "algebra_142",   # Unique ID
    "input": "Solve for x: 2x + 3 = 7",  # Problem statement
    "output": "2",                  # Expected answer
    "metadata": {                   # Benchmark-specific info
        "category": "algebra",
        "difficulty": "easy"
    }
}

# Stored as byte-level text (following BDH byte-level training)
# Input and output concatenated with special separator: <|input|>...<|sep|>...<|output|>
```

### Format Conversion Examples

**MATH**:
```
Input: "Problem: Solve for x: 2x + 3 = 7\nShow your work."
Output: "x = 2"
```

**HumanEval**:
```
Input: "def is_prime(n: int) -> bool:\n    \"\"\"Return True if n is prime.\"\"\"\n    "
Output: "if n < 2: return False\n    for i in range(2, int(n**0.5)+1):\n        if n % i == 0: return False\n    return True"
```

**ProntoQA**:
```
Input: "Premises: All cats are mammals. All mammals are animals. Conclusion: All cats are animals. Is this valid?"
Output: "Valid"
```

**ARC**:
```
Input: "Input grid: [[0,1,0],[1,1,1],[0,1,0]]\nRule: Find the pattern.\nOutput grid: "
Output: "[[1,0,1],[0,0,0],[1,0,1]]"
```

---

## Phase 3: Dataset Splitting Strategy

### Training Benchmarks (20% train / 80% test)

For each of the 10 training benchmarks:

```python
total_problems = load_benchmark(benchmark_name)

# Stratified split if possible (by difficulty/category)
train_split = stratified_sample(total_problems, fraction=0.20)
test_split = remaining(total_problems, train_split)

# Save
save_to_file(f"training-datasets/{benchmark_name}/train.txt", train_split)
save_to_file(f"training-datasets/{benchmark_name}/test.txt", test_split)
```

**Important**: Use fixed random seed for reproducibility

### Mixed Training Data

```python
# During training, create batches by uniform sampling
# Each batch has ~10% from each benchmark (approximately)

batch_composition = {
    'ProntoQA': sample_n(prontoqa_train, batch_size // 10),
    'ETHICS': sample_n(ethics_train, batch_size // 10),
    'LSAT': sample_n(lsat_train, batch_size // 10),
    'FOLIO': sample_n(folio_train, batch_size // 10),
    'ReClor': sample_n(reclor_train, batch_size // 10),
    'HumanEval': sample_n(humaneval_train, batch_size // 10),
    'APPS': sample_n(apps_train, batch_size // 10),
    'GSM8K': sample_n(gsm8k_train, batch_size // 10),
    'MATH': sample_n(math_train, batch_size // 10),
    'ARC': sample_n(arc_train, batch_size // 10),
}

# Shuffle and create batch
mixed_batch = shuffle(concatenate(batch_composition.values()))
```

---

## Phase 4: Training Configuration

### Model Architecture
```python
BDH_CONFIG = BDHConfig(
    n_layer=6,                        # 0-5 layers
    n_embd=256,                       # Embedding dimension
    dropout=0.1,
    n_head=4,                         # Attention heads
    mlp_internal_dim_multiplier=128,  # 32,768 neurons per layer
    vocab_size=256,                   # Byte-level
)
```

### Training Hyperparameters
```python
BLOCK_SIZE = 512              # Longer context for complex problems
BATCH_SIZE = 32               # Per GPU
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.1
MAX_ITERS = 5000              # Based on MATH convergence (~4.7K)

# Multi-GPU setup
DEVICES = ['cuda:0', 'cuda:1']  # NVLink enabled
```

### Convergence Criteria

Based on MATH experiments:
- **Don't stop at loss plateau!** Layer patterns still evolving
- Monitor:
  1. Training loss
  2. Validation loss per benchmark
  3. **Layer activation patterns** (most critical!)
  4. Dominant layer per benchmark type

**Convergence = Loss plateau AND layer patterns stabilized**

---

## Phase 5: Training Monitoring

### Layer Activation Tracking

Every 100 iterations:
```python
model.enable_capture()

# Run validation batch from each benchmark
for benchmark in all_benchmarks:
    val_batch = get_val_batch(benchmark)
    model(val_batch)

    # Extract layer activations
    layer_stats = model.get_sparsity_stats()

    # Log per-benchmark layer patterns
    log_layer_activation(benchmark, layer_stats, iteration)

model.disable_capture()
```

### Metrics to Track
1. **Training loss** (overall)
2. **Validation loss per benchmark** (10 separate curves)
3. **Layer activation patterns**:
   - Max activation per layer per benchmark
   - Dominant layer per benchmark
   - Layer specialization evolution over time
4. **Gradient flow** per layer
5. **Learning rate** (with warmup + decay)

### Checkpointing Strategy
- Save every 500 iterations
- Save when dominant layer shifts (important events!)
- Keep final converged model

---

## Phase 6: Evaluation Protocol

### Phase 6A: In-Distribution Testing (80% held-out)

For each of 10 training benchmarks:
```python
test_data = load_test_split(benchmark)  # 80% held out

# Baseline evaluation (no rewards)
baseline_accuracy = evaluate(model, test_data)

# Reward-based evaluation
reward_accuracy = evaluate_with_rewards(model, test_data, num_feedback_iterations=10)

results[benchmark] = {
    'baseline': baseline_accuracy,
    'post_reward': reward_accuracy,
    'improvement': reward_accuracy - baseline_accuracy
}
```

### Phase 6B: Out-of-Distribution Testing (Reserved benchmarks)

For each of 8 reserved benchmarks (never seen during training):
```python
test_data = load_full_benchmark(benchmark)  # 100% used for testing

# Baseline evaluation
baseline_accuracy = evaluate(model, test_data)

# Reward-based evaluation
reward_accuracy = evaluate_with_rewards(model, test_data, num_feedback_iterations=10)

# Layer activation analysis
layer_pattern = analyze_layer_activations(model, test_data)

results[benchmark] = {
    'baseline': baseline_accuracy,
    'post_reward': reward_accuracy,
    'improvement': reward_accuracy - baseline_accuracy,
    'dominant_layer': layer_pattern.dominant_layer,
    'transfer_type': classify_transfer_type(benchmark, training_benchmarks)
}
```

### Transfer Type Classification

Classify each reserved benchmark by similarity to training data:

**Near Transfer** (similar to trained domains):
- MBPP → HumanEval (both Python programming)
- LogiQA 2.0 → LSAT/FOLIO (logical reasoning)
- AR-LSAT → LSAT (same source)

**Medium Transfer**:
- CodeContests → APPS (programming but different style)
- SCRUPLES → ETHICS (moral reasoning)

**Far Transfer** (novel domains):
- BigCodeBench (complex code with dependencies)
- EthicsMH (mental health - novel subdomain)
- LogicBench (systematic inference - novel format)

---

## Phase 7: Analysis and Reporting

### Key Outputs

**Training Analysis**:
1. `training_curves.png` - Loss evolution for all benchmarks
2. `layer_evolution.png` - How dominant layer changes over training
3. `layer_specialization_heatmap.png` - Which layers activate for which benchmarks
4. `convergence_report.md` - When/how model converged

**Evaluation Results**:
1. `benchmark_accuracy_table.csv` - All 18 benchmarks, baseline + reward
2. `transfer_analysis.md` - Near/medium/far transfer performance
3. `layer_activation_per_benchmark.png` - Which layers activate during evaluation
4. `reward_learning_curves.png` - Improvement from feedback per benchmark

**Research Findings**:
1. `MULTI_DOMAIN_FINDINGS.md` - Main scientific conclusions
2. `LAYER_SPECIALIZATION_REPORT.md` - How layers organize for multi-domain
3. `TRANSFER_LEARNING_ANALYSIS.md` - What transfers, what doesn't, and why

---

## Implementation Timeline (Estimated)

**Week 1: Dataset Preparation**
- Day 1-2: Download and convert 7 new benchmarks
- Day 3-4: Create 20/80 splits
- Day 5: Build mixed dataloader
- Day 6: Validation and testing

**Week 2: Training**
- Day 1: Set up training infrastructure
- Day 2-6: Train to convergence (~5K iters, ~5 days if similar to MATH)
- Day 7: Final checkpointing and validation

**Week 3: Evaluation**
- Day 1-2: In-distribution testing (10 benchmarks × 2 modes)
- Day 3-4: Out-of-distribution testing (8 benchmarks × 2 modes)
- Day 5: Layer activation analysis
- Day 6-7: Generate all visualizations and reports

**Week 4: Analysis and Write-Up**
- Comprehensive analysis of results
- Write research report
- Prepare for publication

---

## File Organization

```
experiments/reasoning_engine/
├── data/
│   ├── raw/                    # Downloaded datasets
│   │   ├── ProntoQA/
│   │   ├── ETHICS/
│   │   ├── LSAT/
│   │   ├── FOLIO/
│   │   ├── ReClor/
│   │   ├── HumanEval/
│   │   ├── APPS/
│   │   ├── MBPP/              # Reserved
│   │   ├── CodeContests/      # Reserved
│   │   ├── BigCodeBench/      # Reserved
│   │   ├── LogiQA/            # Reserved
│   │   ├── AR-LSAT/           # Reserved
│   │   ├── SCRUPLES/          # Reserved
│   │   ├── EthicsMH/          # Reserved
│   │   └── LogicBench/        # Reserved
│   ├── processed/              # Unified format
│   │   └── [benchmark_name]/
│   │       ├── train.txt      # 20% (training benchmarks only)
│   │       └── test.txt       # 80% (or 100% for reserved)
│   └── mixed/                  # Combined training data
│       └── train_mixed.txt    # Interleaved from all 10 benchmarks
├── code/
│   ├── prepare_datasets.py             # Download + convert
│   ├── create_splits.py                # 20/80 splitting
│   ├── mixed_dataloader.py             # Uniform sampling across benchmarks
│   ├── train_reasoning_engine.py       # Main training loop
│   ├── evaluate_baseline.py            # No-reward evaluation
│   ├── evaluate_with_rewards.py        # Reward-based evaluation
│   └── analyze_results.py              # Generate all reports
├── results/
│   ├── checkpoints/
│   │   ├── checkpoint_500.pt
│   │   ├── checkpoint_1000.pt
│   │   └── ...
│   ├── final_model.pt                  # Converged model
│   ├── training_analysis/
│   │   ├── loss_curves.png
│   │   ├── layer_evolution.png
│   │   └── training_log.json
│   └── evaluation_results/
│       ├── in_distribution/
│       │   └── [benchmark]_results.json
│       ├── out_of_distribution/
│       │   └── [benchmark]_results.json
│       ├── layer_activations/
│       │   └── activation_heatmaps.png
│       └── summary_report.md
└── IMPLEMENTATION_PLAN.md              # This file
```

---

## Next Steps

1. ✓ Create `experiments/reasoning_engine/` directory structure
2. Implement `code/prepare_datasets.py` to download and convert benchmarks
3. Test data format conversion on one benchmark
4. Implement mixed dataloader
5. Set up training with layer monitoring
6. Begin training run

**Status**: Ready to begin Phase 1 (Dataset Preparation)
