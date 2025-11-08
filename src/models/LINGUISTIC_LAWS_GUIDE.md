# Linguistic Laws Analysis Guide

## Overview

This module implements analysis based on three fundamental laws of human language that can validate whether our BDH model is learning **natural linguistic structure** or just **memorizing arbitrary patterns**.

## The Three Laws

### 1. Zipf's Law (Frequency-Rank Distribution)

**Law**: `frequency(rank) ∝ 1/rank^α`

**For natural language**: α ≈ 1.0

**What it means**:
- The most common word appears ~2x as often as the 2nd most common
- The 2nd most common appears ~2x as often as the 4th most common
- Creates a power-law distribution (few items dominate, long tail of rare items)

**Example**:
```
Rank 1: "the" (7% of all words)
Rank 2: "of" (~3.5%)
Rank 3: "and" (~2.3%)
Rank 10: "in" (~0.7%)
Rank 100: "people" (~0.07%)
```

**Why it matters for BDH**:
- If α ≈ 1.0: Model learned natural frequency distribution ✅
- If α >> 1: Too sparse (only memorized a few patterns) ❌
- If α << 1: Too uniform (no structure, random) ❌

---

### 2. Brevity Law (Zipf's Law of Abbreviation)

**Law**: Shorter items are used more frequently

**Correlation**: `length ∝ -log(frequency)`

**For natural language**: r ≈ -0.5 to -0.7 (strong negative correlation)

**What it means**:
- Common words are short: "the" (3), "a" (1), "of" (2)
- Rare words are longer: "antidisestablishmentarianism" (28)
- Communication efficiency: frequently used → shorter (less effort)

**Example**:
```
"I" (1 char) - very common
"it" (2 chars) - very common
"the" (3 chars) - very common
"because" (7 chars) - common
"nevertheless" (12 chars) - uncommon
"antidisestablishmentarianism" (28 chars) - very rare
```

**Why it matters for BDH**:
- If correlation < -0.3: Model learned efficiency principle ✅
- If correlation ≈ 0: No length-frequency relationship ❌
- If correlation > 0: Backwards (common words are long?!) ❌

---

### 3. Menzerath's Law (Longer → Shorter Constituents)

**Law**: Longer constructs use shorter constituents

**Formula**: `constituent_length ∝ construct_length^(-β)`

**For natural language**: β ≈ 0.3-0.5

**What it means**:
- Short words use longer syllables: "strength" (1 syllable, 8 chars → 8 chars/syllable)
- Long words use shorter syllables: "university" (4 syllables, 10 chars → 2.5 chars/syllable)
- Longer sentences use shorter words
- Longer paragraphs use shorter sentences

**Example**:
```
Word length | Avg syllable length
------------|--------------------
3 chars     | 3.0 chars/syllable (e.g., "cat")
6 chars     | 2.5 chars/syllable (e.g., "table")
9 chars     | 2.25 chars/syllable (e.g., "wonderful")
12 chars    | 2.0 chars/syllable (e.g., "relationship")
```

**Why it matters for BDH**:
- If β ≈ 0.3-0.5: Model learned compositional balance ✅
- If β ≈ 0: No compositional structure ❌
- If β < 0: Backwards (longer words use longer syllables?!) ❌

---

## Usage in BDH Training

### Basic Usage

```python
from src.models.linguistic_laws import LinguisticLawsAnalyzer, LinguisticLawsConfig

# Setup
config = LinguisticLawsConfig(
    min_frequency=5,
    save_plots=True,
    output_dir=Path("runs/my_run/linguistic_analysis")
)

analyzer = LinguisticLawsAnalyzer(config)

# Generate text from model
generated_text = model.generate(prompt, max_length=1000)

# Analyze
metrics = analyzer.analyze_text(generated_text)

# Validate naturalness
validation = analyzer.validate_naturalness(metrics)

print(f"Zipf alpha (words): {metrics['zipf_zipf_alpha_words']:.2f}")
print(f"Brevity correlation: {metrics['brevity_brevity_correlation_words']:.2f}")
print(f"Menzerath beta: {metrics['menzerath_menzerath_beta']:.2f}")
print(f"Overall natural? {validation['overall_natural']}")
```

### Integration with Training Loop

```python
# In train.py, every N iterations
if iteration % 1000 == 0:
    # Generate sample text
    model.eval()
    with torch.no_grad():
        generated = model.generate(
            prompt_tokens,
            max_new_tokens=500,
            temperature=0.8
        )
    generated_text = tokenizer.decode(generated)

    # Analyze linguistic properties
    ling_metrics = linguistic_analyzer.analyze_text(generated_text)
    ling_validation = linguistic_analyzer.validate_naturalness(ling_metrics)

    # Log to metrics.jsonl
    metrics.update({
        'linguistic_zipf_alpha': ling_metrics['zipf_zipf_alpha_words'],
        'linguistic_brevity_corr': ling_metrics['brevity_brevity_correlation_words'],
        'linguistic_menzerath_beta': ling_metrics['menzerath_menzerath_beta'],
        'linguistic_is_natural': ling_validation['overall_natural'],
    })
```

---

## Expected Results by Training Stage

### Early Training (< 1K iterations)
```
Zipf alpha: 0.3-0.6 (too uniform)
Brevity correlation: -0.1 to 0.1 (no pattern)
Menzerath beta: 0.0-0.2 (no structure)
Natural? FALSE
```
**Interpretation**: Model hasn't learned language structure yet.

### Mid Training (1K-10K iterations)
```
Zipf alpha: 0.7-0.9 (approaching natural)
Brevity correlation: -0.3 to -0.5 (learning efficiency)
Menzerath beta: 0.3-0.4 (compositional structure emerging)
Natural? PARTIAL
```
**Interpretation**: Model learning patterns, but not fully natural yet.

### Late Training (10K+ iterations, converged)
```
Zipf alpha: 0.95-1.05 (natural distribution!)
Brevity correlation: -0.5 to -0.7 (efficient!)
Menzerath beta: 0.35-0.45 (compositional!)
Natural? TRUE
```
**Interpretation**: Model learned natural language structure! ✅

---

## Comparison: BDH vs Control

**Hypothesis**: Layer 0 constraint forces better linguistic structure.

### Control (Unconstrained)
```
Zipf alpha: 0.85 (less structured)
Brevity correlation: -0.35 (weak efficiency)
Menzerath beta: 0.25 (weak composition)
Natural? PARTIAL
```
**Why**: Distributed representations → less clear frequency structure.

### L0 (Top-85 Constraint)
```
Zipf alpha: 1.02 (highly structured!)
Brevity correlation: -0.58 (strong efficiency!)
Menzerath beta: 0.42 (strong composition!)
Natural? TRUE
```
**Why**: Bottleneck forces efficient primitive mapping → clearer linguistic structure emerges.

---

## Dashboard Integration

**Proposed Charts**:

1. **Zipf Distribution Plot** (log-log):
   - X-axis: Rank
   - Y-axis: Frequency
   - Line: Fitted power law
   - Reference: Perfect Zipf (α=1.0)

2. **Brevity Law Scatter**:
   - X-axis: Word length
   - Y-axis: Log frequency
   - Trend line with correlation coefficient

3. **Menzerath Law Plot** (log-log):
   - X-axis: Word length
   - Y-axis: Average syllable length
   - Fitted line with β exponent

4. **Linguistic Naturalness Meter**:
   - Gauge showing overall naturalness score
   - Green = all laws satisfied
   - Yellow = partial
   - Red = not natural

**Metrics to Track Over Time**:
```python
# In live_metrics.py
def create_linguistic_laws_chart(all_metrics):
    """Track linguistic law metrics over training."""
    iterations = [m['iteration'] for m in all_metrics]

    # Zipf alpha (should converge to 1.0)
    zipf_alphas = [m.get('linguistic_zipf_alpha', 0) for m in all_metrics]

    # Brevity correlation (should become more negative)
    brevity_corrs = [m.get('linguistic_brevity_corr', 0) for m in all_metrics]

    # Menzerath beta (should converge to 0.3-0.5)
    menzerath_betas = [m.get('linguistic_menzerath_beta', 0) for m in all_metrics]

    # Plot all three on same chart with reference lines
    ...
```

---

## Research Questions This Answers

### 1. Does the Layer 0 bottleneck improve linguistic structure?
**Test**: Compare Zipf alpha between Control and L0
- **Hypothesis**: L0 has α closer to 1.0 (more natural)
- **Measurement**: Plot both distributions, compare α and R²

### 2. Does the model learn efficiency (Brevity Law)?
**Test**: Track brevity correlation over training
- **Hypothesis**: Should become increasingly negative as training progresses
- **Measurement**: Correlation should reach -0.5 to -0.7 at convergence

### 3. Does the model learn compositional structure (Menzerath)?
**Test**: Analyze word-syllable relationship
- **Hypothesis**: β should be ~0.3-0.5 (natural composition)
- **Measurement**: Fit Menzerath curve, check β exponent

### 4. At what layer does linguistic structure emerge?
**Test**: Generate text from different layers (if possible)
- **Layer 0**: Should NOT follow linguistic laws (just characters)
- **Layer 1**: Bigrams might show weak Zipf
- **Layer 2**: Words should show strong Zipf, Brevity, Menzerath
- **Layer 3+**: Phrases/sentences should show all laws

### 5. Is the model memorizing or generalizing?
**Test**: All three laws together
- **Memorizing**: Random patterns, no law compliance
- **Generalizing**: All three laws satisfied (α≈1, r<-0.3, β≈0.4)

---

## Implementation Checklist

### Phase 1: Basic Analysis
- [x] Implement `linguistic_laws.py` module
- [ ] Test on sample text (Shakespeare, GSM8K)
- [ ] Verify plots generated correctly
- [ ] Validate against known corpora

### Phase 2: Training Integration
- [ ] Add to training loop (every 1K iterations)
- [ ] Log metrics to `metrics.jsonl`
- [ ] Generate plots in `runs/EXPERIMENT/linguistic_analysis/`

### Phase 3: Dashboard Integration
- [ ] Add linguistic laws charts to dashboard
- [ ] Real-time tracking during training
- [ ] Comparison view (Control vs L0)

### Phase 4: Research Analysis
- [ ] Compare Control vs L0 at convergence
- [ ] Track emergence of laws over training
- [ ] Layer-wise analysis (if feasible)
- [ ] Publish findings

---

## References

**Academic Papers**:
- Zipf, G. K. (1949). *Human Behavior and the Principle of Least Effort*
- Menzerath, P. (1954). *Die Architektonik des deutschen Wortschatzes*
- Piantadosi et al. (2011). *Word lengths are optimized for efficient communication*
- Ferrer-i-Cancho & Solé (2003). *Least effort and the origins of scaling in human language*

**Why These Laws Are Universal**:
- Found in ALL human languages (English, Chinese, Arabic, etc.)
- Also found in: Programming languages, music, biological systems
- Reflects fundamental information-theoretic principles
- Zipf → Optimal information compression
- Brevity → Communication efficiency
- Menzerath → Hierarchical compositionality

**If BDH violates these laws → Not learning natural structure**
**If BDH follows these laws → Strong evidence of linguistic competence** ✅

---

## Expected Output Format

```json
{
  "iteration": 10000,
  "train_loss": 2.34,

  // Zipf's Law (words)
  "linguistic_zipf_alpha_words": 1.02,
  "linguistic_zipf_r_squared_words": 0.94,
  "linguistic_top_10_coverage_words": 0.23,
  "linguistic_top_100_coverage_words": 0.51,

  // Zipf's Law (bigrams)
  "linguistic_zipf_alpha_bigrams": 0.87,
  "linguistic_zipf_r_squared_bigrams": 0.89,

  // Brevity Law
  "linguistic_brevity_correlation_words": -0.58,
  "linguistic_mean_length_words": 4.3,

  // Menzerath's Law
  "linguistic_menzerath_beta": 0.42,
  "linguistic_menzerath_r_squared": 0.76,

  // Validation
  "linguistic_is_natural": true,
  "linguistic_zipf_natural": true,
  "linguistic_brevity_natural": true,
  "linguistic_menzerath_natural": true
}
```

This provides **quantitative validation** that the model learned natural language structure!
