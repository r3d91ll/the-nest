# Multi-Domain Reasoning Engine - Benchmark Summary

**Total Benchmarks**: 10
**Core Benchmarks**: 8 (excluding deprecated)
**Total Training Examples**: 19,016
**Total Testing Examples**: 76,082

## Benchmark Details

| Benchmark | Train | Test | Total | Domain |
|-----------|-------|------|-------|--------|
| MATH | 500 | 2000 | 2500 | Competition Math |
| arc | 319 | 1276 | 1595 | Abstract Reasoning |
| ethics | 15895 | 63580 | 79475 | Moral Reasoning |
| folio | 240 | 964 | 1204 | First-Order Logic |
| gsm8k | 1494 | 5979 | 7473 | Grade School Math |
| humaneval | 32 | 132 | 164 | Code Generation (deprecated) |
| logic_reasoning | 200 | 800 | 1000 | Logical Reasoning |
| lsat | 82 | 331 | 413 | Law School Reasoning |
| mbpp | 194 | 780 | 974 | Python Programming |
| prontoqa | 60 | 240 | 300 | Logic (deprecated) (deprecated) |

## Domain Coverage

### Mathematical Reasoning
- GSM8K: Grade school math word problems
- MATH: Competition-level mathematics (LaTeX format)

### Abstract Reasoning
- ARC: Visual pattern recognition (grid format)

### Programming
- MBPP: Python programming problems with tests
- APPS: Advanced programming (introductory + interview levels)

### Ethical Reasoning
- ETHICS: Moral decision-making scenarios

### Logical Reasoning
- Logic Reasoning: Synthetic syllogisms and conditionals
- LSAT: Law school analytical reasoning
- FOLIO: First-order logic in natural language

## Training Strategy

1. **Data Split**: 20% train / 80% test (out-of-distribution evaluation)
2. **Sampling**: Uniform sampling across all domains
3. **Format**: Preserve native formats (LaTeX, Python, grids, text)
4. **Convergence**: Train to full convergence (~5K iterations)
5. **Monitoring**: Track layer activation patterns throughout

## Research Questions

1. How do neurons self-organize across diverse domains?
2. Which layers specialize for different reasoning types?
3. Do mathematical and logical reasoning share primitives?
4. How does training depth affect layer specialization?
5. Can we observe multi-domain primitive formation?

## Next Steps

1. Build mixed dataloader with uniform sampling
2. Implement training script with layer monitoring
3. Train BDH model to convergence
4. Analyze layer specialization patterns
5. Compare to single-domain models (Shakespeare, ARC, MATH)
