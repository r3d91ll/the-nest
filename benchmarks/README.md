# BDH Benchmarks

Centralized benchmarks for evaluating BDH models.

## Structure

```
benchmarks/
├── arc/           # ARC-AGI evaluation data (~400 puzzles)
├── gsm8k/         # GSM8K grade school math (~1,300 test problems)
├── math/          # MATH competition problems (~5,000 test problems)
├── scripts/       # Benchmark runner scripts
│   ├── run_baseline.py      # Run benchmarks WITHOUT rewards
│   └── run_with_rewards.py  # Run benchmarks WITH reward signals
└── results/       # Benchmark results (gitignored)
```

## Available Benchmarks

### 1. ARC-AGI (Abstraction and Reasoning Corpus)
- **Source**: `ARC-AGI/data/evaluation/`
- **Count**: ~400 visual reasoning puzzles
- **Format**: JSON grid transformations
- **Purpose**: Test abstract reasoning and pattern recognition

### 2. GSM8K (Grade School Math 8K)
- **Source**: `training-datasets/gsm8k/test.txt`
- **Count**: ~1,300 problems
- **Format**: Natural language math word problems
- **Purpose**: Test arithmetic reasoning and problem solving

### 3. MATH (Mathematics Dataset)
- **Source**: `training-datasets/MATH/test.txt`
- **Count**: ~5,000 problems
- **Format**: Competition-level math problems
- **Purpose**: Test advanced mathematical reasoning

## Benchmark Protocols

### Baseline (No Rewards)
Run model on benchmarks as-is, no feedback:
```bash
python scripts/run_baseline.py --model path/to/checkpoint.pt --benchmark all
```

### With Rewards (Post-Training Learning)
Run model with reward signals for correct/incorrect answers:
```bash
python scripts/run_with_rewards.py --model path/to/checkpoint.pt --benchmark all --reward-iterations 100
```

Tests the model's ability to learn from reward signals after backprop training is complete.

## Results Format

Results saved to `results/YYYYMMDD_HHMMSS/`:
- `baseline_scores.json` - Accuracy without rewards
- `reward_scores.json` - Accuracy with reward learning
- `comparison.json` - Delta showing post-training learning ability

## Usage

See `scripts/README.md` for detailed usage instructions.
