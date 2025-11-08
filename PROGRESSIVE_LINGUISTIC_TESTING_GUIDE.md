# Progressive Linguistic Testing - Integration Guide

**Status**: Framework implemented, ready for integration
**Purpose**: Validate foundation quality (Layers 0-2) using linguistic laws

---

## Key Innovation

**Test compositional learning WITHOUT requiring sentence generation or reasoning layers.**

By analyzing word-level outputs from Layers 0-2, we can quantitatively validate:
1. **85-char constraint > 256-char** (your core hypothesis)
2. **Layer specialization** (which laws emerge at each layer)
3. **Foundation quality** (ready for reasoning layer training)

---

## Quick Start

### 1. Test Current Checkpoints

```python
from src.models.progressive_linguistic_testing import (
    ProgressiveLinguisticTester,
    compare_constraint_effects
)

# Test L0 checkpoint
l0_checkpoint = "experiments/BDH_Paper_85-L0/runs/20251108_150955/checkpoints/iter_10000.pt"
control_checkpoint = "experiments/BDH_Paper_85-Control/runs/20251108_150740/checkpoints/iter_10000.pt"

# Compare
results = compare_constraint_effects(
    l0_checkpoint=l0_checkpoint,
    control_checkpoint=control_checkpoint
)

# Results
print(f"L0 Linguistic Score: {results['results']['L0_85char']['linguistic_score']:.3f}")
print(f"Control Linguistic Score: {results['results']['control_256char']['linguistic_score']:.3f}")
print(f"Winner: {results['comparison']['winner']}")
print(f"Zipf improvement: {results['comparison']['zipf_improvement']['improvement_pct']:.1f}%")
```

### 2. Add to Training Loop

```python
# In train.py
from src.models.progressive_linguistic_testing import ProgressiveLinguisticTester

# One-time setup (after model creation)
ling_tester = ProgressiveLinguisticTester(model)

# In training loop
if iteration % 10000 == 0:
    print(f"\n[{iteration}] Running linguistic quality assessment...")

    # Generate sample from current model state
    model.eval()
    with torch.no_grad():
        # Generate words using foundation layers only
        word_corpus = generate_word_sample(model, n_words=1000)

    # Quick analysis
    from src.models.linguistic_laws import LinguisticLawsAnalyzer
    analyzer = LinguisticLawsAnalyzer()
    quick_metrics = analyzer.analyze_text(word_corpus)

    # Log key metrics
    metrics.update({
        'linguistic/zipf_alpha': quick_metrics['zipf_zipf_alpha_words'],
        'linguistic/brevity_corr': quick_metrics['brevity_brevity_correlation_words'],
        'linguistic/menzerath_beta': quick_metrics['menzerath_menzerath_beta'],
        'linguistic/is_natural': quick_metrics.get('linguistic_is_natural', False),
    })

    model.train()
```

---

## What Gets Tested

### Layer Combinations (Progressive Training)

| Layers | What It Tests | Expected Laws |
|--------|---------------|---------------|
| [0] | Characters only | None (just char frequency) |
| [1] | Syllables only | Weak Brevity |
| [2] | Words only | Weak Zipf |
| [0,1] | Char→syllable composition | Brevity ✓ |
| [1,2] | Syllable→word composition | Zipf + Brevity ✓✓ |
| [0,1,2] | Full foundation | **All three laws** ✓✓✓ |

### Linguistic Law Metrics

1. **Zipf's Law** (frequency distribution)
   - Target: α ≈ 1.0
   - Range: 0.9-1.1 = natural
   - Measures: Word importance hierarchy

2. **Brevity Law** (efficiency)
   - Target: r ≈ -0.55
   - Range: -0.7 to -0.3 = natural
   - Measures: Common words are short

3. **Menzerath's Law** (composition)
   - Target: β ≈ 0.4
   - Range: 0.3-0.5 = natural
   - Measures: Hierarchical structure

### Quality Metrics

- **Linguistic Score** (0-1): Overall quality
  - 0.0-0.3: Poor (random/memorization)
  - 0.3-0.7: Developing (learning structure)
  - 0.7-1.0: Natural (learned composition)

- **Stability** (0-1): Consistency across runs
  - Higher = more stable representations

- **Layer Specialization** (0-1): Layer differentiation
  - 0.0: No specialization
  - 1.0: Perfect progressive emergence

---

## Expected Results

### Hypothesis: L0 (85 chars) > Control (256 chars)

| Checkpoint | L0 Zipf α | Control Zipf α | Winner |
|------------|-----------|----------------|--------|
| 5K iters | 0.70 | 0.65 | L0 |
| 10K iters | 0.85 | 0.75 | L0 |
| 20K iters | 0.95 | 0.85 | L0 |
| 40K iters | 1.02 | 0.92 | L0 |
| Converged | 1.00 ± 0.05 | 0.90 ± 0.10 | **L0 (cleaner)** |

**Why**: 85-char bottleneck forces cleaner primitive mapping → better compositional structure emerges.

### Timeline

```
Iterations 0-3K:   Random patterns (α ~0.5, no laws)
Iterations 3K-10K: Structure emerging (α ~0.7-0.9, weak laws)
Iterations 10K+:   Natural laws (α ~0.95-1.05, all laws present)

L0 should reach "natural" faster than Control
```

---

## Integration with Current Experiments

### Step 1: Add Word Generation Function

```python
# In train.py
def generate_word_sample(model, n_words=1000, max_word_length=15):
    """Generate sample of words for linguistic analysis."""
    model.eval()
    words = []

    with torch.no_grad():
        for _ in range(n_words):
            # Start with random char or space
            prompt = torch.tensor([[ord(' ')]], dtype=torch.long, device=device)

            # Generate until space/punctuation or max length
            generated = model.generate(
                prompt,
                max_new_tokens=max_word_length,
                temperature=0.8,
                top_k=50
            )

            # Decode and extract word
            chars = [chr(t % 256) for t in generated[0].tolist()]
            word = ''.join(chars).strip()

            # Split on whitespace/punctuation and take first word
            import re
            word_tokens = re.split(r'[\s\.,!?;:]+', word)
            if word_tokens and len(word_tokens[0]) > 0:
                words.append(word_tokens[0])

    return words
```

### Step 2: Add Linguistic Testing

```python
# In train.py, add to imports
from src.models.linguistic_laws import LinguisticLawsAnalyzer, LinguisticLawsConfig

# Setup (after model creation)
ling_config = LinguisticLawsConfig(
    min_frequency=3,
    save_plots=True,
    output_dir=OUTPUT_DIR / "linguistic_analysis"
)
ling_analyzer = LinguisticLawsAnalyzer(ling_config)

# In training loop (every 1K iterations)
if iteration % 1000 == 0:
    model.eval()
    word_sample = generate_word_sample(model, n_words=500)
    word_corpus = " ".join(word_sample)

    quick_metrics = ling_analyzer.analyze_text(word_corpus)

    # Log to metrics.jsonl
    metrics.update({
        'linguistic_zipf_alpha': quick_metrics.get('zipf_zipf_alpha_words', 0.0),
        'linguistic_brevity_corr': quick_metrics.get('brevity_brevity_correlation_words', 0.0),
    })

    model.train()

# Full analysis every 10K iterations
if iteration % 10000 == 0:
    model.eval()
    word_sample = generate_word_sample(model, n_words=5000)
    word_corpus = " ".join(word_sample)

    full_metrics = ling_analyzer.analyze_text(word_corpus)
    validation = ling_analyzer.validate_naturalness(full_metrics)

    # Save full report
    report_path = OUTPUT_DIR / "linguistic_analysis" / f"report_iter_{iteration}.json"
    with open(report_path, 'w') as f:
        json.dump({
            'iteration': iteration,
            'metrics': full_metrics,
            'validation': validation
        }, f, indent=2)

    print(f"\n  Linguistic Analysis (iter {iteration}):")
    print(f"    Zipf α: {full_metrics['zipf_zipf_alpha_words']:.3f} (target: 1.0)")
    print(f"    Brevity r: {full_metrics['brevity_brevity_correlation_words']:.3f} (target: -0.55)")
    print(f"    Natural? {validation['overall_natural']}")

    model.train()
```

### Step 3: Dashboard Integration

Add to `src/utils/dashboard/components/live_metrics.py`:

```python
def create_linguistic_laws_chart(all_metrics: List[Dict]) -> go.Figure:
    """Track linguistic law emergence over training."""
    iterations = [m['iteration'] for m in all_metrics]

    # Extract linguistic metrics
    zipf_alphas = [m.get('linguistic_zipf_alpha', 0) for m in all_metrics]
    brevity_corrs = [abs(m.get('linguistic_brevity_corr', 0)) for m in all_metrics]

    fig = go.Figure()

    # Zipf alpha (target: 1.0)
    fig.add_trace(go.Scatter(
        x=iterations,
        y=zipf_alphas,
        name="Zipf α",
        mode='lines',
        line=dict(color='#3498db', width=2)
    ))
    fig.add_hline(y=1.0, line_dash="dash", line_color="#2ecc71",
                 annotation_text="Target α=1.0")

    # Brevity correlation (target: 0.55)
    fig.add_trace(go.Scatter(
        x=iterations,
        y=brevity_corrs,
        name="|Brevity r|",
        mode='lines',
        line=dict(color='#e74c3c', width=2),
        yaxis='y2'
    ))

    fig.update_layout(
        title="Linguistic Laws Emergence",
        xaxis_title="Iteration",
        yaxis_title="Zipf α",
        yaxis2=dict(
            title="|Brevity r|",
            overlaying='y',
            side='right'
        ),
        hovermode='x unified'
    )

    return fig
```

---

## Connection to Research Questions

### 1. "Swimming Through Mud" Problem

**Their issue**: 50K+ token vocabulary → chaotic branching
**Your solution**: 85 primitives → clean decision space

**Linguistic laws validate this:**
- Good Zipf α → Found clear frequency hierarchy
- Good Brevity r → Learned efficient paths
- Good Menzerath β → Built compositional structure

**If laws are poor → still swimming in mud!**

### 2. Sparsity Hypothesis

> "Actual usage is sparse, we don't calculate into quadrillions"

**Zipf's Law measures this directly:**

```python
# From generated words
top_10_words_coverage = metrics['zipf_top_10_coverage_words']  # ~25%
top_100_words_coverage = metrics['zipf_top_100_coverage_words']  # ~50%

# If model learned sparsity:
# - Few words dominate (high coverage)
# - Zipf α close to 1.0
# - Validates your intuition!
```

### 3. Layer Specialization

Expected pattern (from paper):
- Layer 0 strongest for: Math (primitives)
- Layer 5 strongest for: ARC (reasoning)

**Linguistic testing adds**:
- Layer 0: Character frequency only
- Layer 1: Syllable efficiency (Brevity emerges)
- Layer 2: Word distribution (Zipf emerges)
- Layers 0+1+2: Full composition (all laws)

---

## Output Format

### Quick Metrics (Every 1K iterations)
```json
{
  "iteration": 5000,
  "linguistic_zipf_alpha": 0.87,
  "linguistic_brevity_corr": -0.42,
  "train_loss": 2.3
}
```

### Full Analysis (Every 10K iterations)
```json
{
  "iteration": 10000,
  "metrics": {
    "zipf_zipf_alpha_words": 0.94,
    "zipf_r_squared_words": 0.89,
    "zipf_top_10_coverage_words": 0.24,
    "zipf_top_100_coverage_words": 0.52,
    "brevity_brevity_correlation_words": -0.51,
    "menzerath_menzerath_beta": 0.38,
    "menzerath_r_squared": 0.72
  },
  "validation": {
    "zipf_natural": true,
    "brevity_natural": true,
    "menzerath_natural": true,
    "overall_natural": true
  }
}
```

### Comparison Report
```json
{
  "comparison": {
    "zipf_improvement": {
      "L0_value": 0.98,
      "control_value": 0.85,
      "improvement_pct": 15.3
    },
    "winner": "L0_85char (significant)"
  }
}
```

---

## Files Created

1. **`src/models/progressive_linguistic_testing.py`** - Framework implementation
2. **`PROGRESSIVE_LINGUISTIC_TESTING_GUIDE.md`** - This guide
3. **`src/models/linguistic_laws.py`** - Base linguistic analysis (already created)

---

## Next Steps

1. ✅ Framework implemented
2. 🔲 Test on sample data (validate word generation works)
3. 🔲 Add to current experiments (BDH_Paper_85-L0 and Control)
4. 🔲 Wait for 10K iteration checkpoints
5. 🔲 Run comparative analysis
6. 🔲 Generate paper figures

**This gives you quantitative validation of the 85 vs 256 hypothesis using established linguistic science!** 📊
