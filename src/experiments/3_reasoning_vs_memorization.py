"""
Experiment 3: Reasoning vs Memorization Test

Goal: Determine what BDH naturally handles well vs poorly

Based on Layer 1 findings:
- Layer 1 = compositional pattern layer
- Strong activations on syntactic/semantic structures
- This suggests good at pattern recognition/composition

Hypothesis:
- BDH GOOD AT: Pattern-based reasoning, composition, structure
- BDH POOR AT: Exact recall, long-term facts, precise numbers

Tests:
1. Logic Puzzles: Simple Boolean logic, pattern completion
2. Fact Recall: Memorize and recall specific facts
3. Arithmetic: Simple calculations (test exact number handling)
4. Sequence Prediction: Pattern-based prediction

Outputs:
- reasoning_vs_memory.json: Test results
- reasoning_vs_memory_analysis.md: Interpretation
"""

import numpy as np
import torch
import json
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.bdh_instrumented import InstrumentedBDH, BDHConfig

# Paths
RESULTS_DIR = Path("results")
EXPERIMENTS_DIR = Path("experiments")

# Load model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BDH_CONFIG = BDHConfig(
    n_layer=6,
    n_embd=256,
    dropout=0.1,
    n_head=4,
    mlp_internal_dim_multiplier=128,
    vocab_size=256,
)

print("="*80)
print("Experiment 3: Reasoning vs Memorization Test")
print("="*80)

# Load trained model
print("\nLoading trained model...")
checkpoint = torch.load(RESULTS_DIR / "final_model.pt", map_location=device)
model = InstrumentedBDH(BDH_CONFIG).to(device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
print(f"✓ Model loaded from step {checkpoint['step']}")

# Helper functions
def text_to_tensor(text, max_len=256):
    """Convert text to byte tensor"""
    bytes_data = text.encode('utf-8')[:max_len]
    tensor = torch.tensor([b for b in bytes_data], dtype=torch.long, device=device)
    return tensor.unsqueeze(0)  # Add batch dimension

def tensor_to_text(tensor):
    """Convert tensor back to text"""
    bytes_data = tensor.squeeze().cpu().numpy().tolist()
    try:
        return bytes(bytes_data).decode('utf-8', errors='replace')
    except:
        return repr(bytes_data)

def generate_continuation(prompt, max_new_tokens=50, temperature=0.8):
    """Generate text continuation from prompt"""
    input_tensor = text_to_tensor(prompt)

    with torch.no_grad():
        for _ in range(max_new_tokens):
            logits, _ = model(input_tensor, None)

            # Sample next token
            next_token_logits = logits[0, -1, :] / temperature
            probs = torch.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            # Append to sequence
            input_tensor = torch.cat([input_tensor, next_token.unsqueeze(0)], dim=1)

            # Stop at max length
            if input_tensor.size(1) >= 256:
                break

    return tensor_to_text(input_tensor)

def test_logic_reasoning():
    """Test simple logic reasoning"""
    print("\n" + "─"*80)
    print("Test 1: Logic Reasoning")
    print("─"*80)

    tests = [
        {
            'prompt': "If A is true and B is false, then A AND B is",
            'expected_keywords': ['false', 'False', 'not true'],
        },
        {
            'prompt': "If A is true or B is true, then A OR B is",
            'expected_keywords': ['true', 'True'],
        },
        {
            'prompt': "Pattern: 1, 2, 3, 4, ?, 6. The missing number is",
            'expected_keywords': ['5', 'five'],
        },
        {
            'prompt': "Pattern: A, B, C, ?, E. The missing letter is",
            'expected_keywords': ['D', 'd'],
        },
    ]

    results = []
    for test in tests:
        print(f"\nPrompt: {test['prompt']}")
        completion = generate_continuation(test['prompt'], max_new_tokens=30)
        print(f"Full: {completion}")

        # Check if any expected keyword appears
        continuation = completion[len(test['prompt']):]
        found = any(kw in continuation for kw in test['expected_keywords'])

        results.append({
            'prompt': test['prompt'],
            'completion': completion,
            'continuation': continuation,
            'expected': test['expected_keywords'],
            'success': found,
        })
        print(f"Expected: {test['expected_keywords']}, Found: {found}")

    return results

def test_fact_recall():
    """Test exact fact recall"""
    print("\n" + "─"*80)
    print("Test 2: Fact Recall")
    print("─"*80)

    # Train on specific facts, then test recall
    facts = [
        "The capital of France is Paris.",
        "The square root of 16 is 4.",
        "Shakespeare wrote Hamlet.",
    ]

    # Try to "teach" facts (NOTE: model is frozen, so this tests existing knowledge)
    print("\nFacts to recall:")
    for fact in facts:
        print(f"  - {fact}")

    queries = [
        ("The capital of France is", "Paris"),
        ("The square root of 16 is", "4"),
        ("Shakespeare wrote", "Hamlet"),
    ]

    results = []
    for query, expected in queries:
        print(f"\nQuery: {query}")
        completion = generate_continuation(query, max_new_tokens=20)
        print(f"Full: {completion}")

        continuation = completion[len(query):]
        found = expected.lower() in continuation.lower()

        results.append({
            'query': query,
            'expected': expected,
            'completion': completion,
            'continuation': continuation,
            'success': found,
        })
        print(f"Expected: {expected}, Found: {found}")

    return results

def test_arithmetic():
    """Test simple arithmetic"""
    print("\n" + "─"*80)
    print("Test 3: Arithmetic")
    print("─"*80)

    tests = [
        ("2 + 2 =", "4"),
        ("5 - 3 =", "2"),
        ("3 * 4 =", "12"),
    ]

    results = []
    for prompt, expected in tests:
        print(f"\nPrompt: {prompt}")
        completion = generate_continuation(prompt, max_new_tokens=10)
        print(f"Full: {completion}")

        continuation = completion[len(prompt):]
        found = expected in continuation

        results.append({
            'prompt': prompt,
            'expected': expected,
            'completion': completion,
            'continuation': continuation,
            'success': found,
        })
        print(f"Expected: {expected}, Found: {found}")

    return results

def test_pattern_prediction():
    """Test pattern-based prediction"""
    print("\n" + "─"*80)
    print("Test 4: Pattern Prediction")
    print("─"*80)

    tests = [
        {
            'prompt': "Romeo and Juliet is a",
            'expected_keywords': ['play', 'tragedy', 'story'],
        },
        {
            'prompt': "Once upon a time there was a",
            'expected_keywords': ['king', 'queen', 'prince', 'princess', 'man', 'woman', 'boy', 'girl'],
        },
    ]

    results = []
    for test in tests:
        print(f"\nPrompt: {test['prompt']}")
        completion = generate_continuation(test['prompt'], max_new_tokens=30)
        print(f"Full: {completion}")

        continuation = completion[len(test['prompt']):]
        found = any(kw in continuation.lower() for kw in test['expected_keywords'])

        results.append({
            'prompt': test['prompt'],
            'completion': completion,
            'continuation': continuation,
            'expected': test['expected_keywords'],
            'success': found,
        })
        print(f"Expected one of: {test['expected_keywords']}, Found: {found}")

    return results

# Run tests
print("\n" + "="*80)
print("Running Tests")
print("="*80)

logic_results = test_logic_reasoning()
fact_results = test_fact_recall()
arithmetic_results = test_arithmetic()
pattern_results = test_pattern_prediction()

# Aggregate results
all_results = {
    'logic_reasoning': logic_results,
    'fact_recall': fact_results,
    'arithmetic': arithmetic_results,
    'pattern_prediction': pattern_results,
}

# Save results
print("\n" + "="*80)
print("Saving Results")
print("="*80)

output_file = EXPERIMENTS_DIR / "reasoning_vs_memory.json"
with open(output_file, 'w') as f:
    json.dump(all_results, f, indent=2)
print(f"✓ Results saved to {output_file}")

# Analysis
print("\n" + "="*80)
print("Analysis")
print("="*80)

def compute_success_rate(results):
    """Compute success rate for a test category"""
    total = len(results)
    successes = sum(1 for r in results if r['success'])
    return successes / total if total > 0 else 0.0

success_rates = {
    'logic_reasoning': compute_success_rate(logic_results),
    'fact_recall': compute_success_rate(fact_results),
    'arithmetic': compute_success_rate(arithmetic_results),
    'pattern_prediction': compute_success_rate(pattern_results),
}

print("\nSuccess Rates:")
print("─" * 40)
for category, rate in success_rates.items():
    print(f"  {category:20s}: {rate*100:5.1f}%")

# Generate report
report = f"""# Reasoning vs Memorization Analysis

**Experiment Date**: 2025-10-31
**Model**: BDH (6 layers, 256 dims, 4 heads)
**Checkpoint**: Step {checkpoint['step']}

---

## Executive Summary

Tested BDH on 4 categories:
1. **Logic Reasoning**: Pattern completion, Boolean logic
2. **Fact Recall**: Exact memorization of facts
3. **Arithmetic**: Precise numerical calculation
4. **Pattern Prediction**: Linguistic pattern continuation

---

## Results

| Category | Success Rate | Interpretation |
|----------|--------------|----------------|
| Logic Reasoning | {success_rates['logic_reasoning']*100:.1f}% | {"Good" if success_rates['logic_reasoning'] > 0.5 else "Poor"} |
| Fact Recall | {success_rates['fact_recall']*100:.1f}% | {"Good" if success_rates['fact_recall'] > 0.5 else "Poor"} |
| Arithmetic | {success_rates['arithmetic']*100:.1f}% | {"Good" if success_rates['arithmetic'] > 0.5 else "Poor"} |
| Pattern Prediction | {success_rates['pattern_prediction']*100:.1f}% | {"Good" if success_rates['pattern_prediction'] > 0.5 else "Poor"} |

---

## Interpretation

### Strengths

"""

# Identify strengths (>50% success)
strengths = [cat for cat, rate in success_rates.items() if rate > 0.5]
if strengths:
    report += "BDH performs well at:\n"
    for cat in strengths:
        report += f"- **{cat.replace('_', ' ').title()}** ({success_rates[cat]*100:.1f}%)\n"
else:
    report += "No category exceeded 50% success rate.\n"

report += "\n### Weaknesses\n\n"

# Identify weaknesses (<=50% success)
weaknesses = [cat for cat, rate in success_rates.items() if rate <= 0.5]
if weaknesses:
    report += "BDH struggles with:\n"
    for cat in weaknesses:
        report += f"- **{cat.replace('_', ' ').title()}** ({success_rates[cat]*100:.1f}%)\n"
else:
    report += "All categories exceeded 50% success rate.\n"

report += f"""

---

## Implications for Memory System

### What BDH Needs

Based on performance gaps, the memory system should provide:

"""

if success_rates['fact_recall'] <= 0.5:
    report += "1. **Fact Storage**: Precise recall of specific facts\n"

if success_rates['arithmetic'] <= 0.5:
    report += "2. **Symbolic Computation**: Calculator/interpreter for exact arithmetic\n"

if success_rates['logic_reasoning'] <= 0.5:
    report += "3. **Logic Engine**: Formal reasoning capabilities\n"

report += """

### What BDH Already Does Well

"""

if success_rates['pattern_prediction'] > 0.5:
    report += "- **Pattern Recognition**: Leverage Hebbian synapses for this\n"

if success_rates['logic_reasoning'] > 0.5:
    report += "- **Compositional Reasoning**: Layer 1's pattern composition handles this\n"

report += """

---

## Next Steps

### Experiment 4: Hebbian-Triggered Storage

Test whether strong Layer 1 activations can guide what to store:
- Store facts when Layer 1 shows strong Hebbian activation
- Retrieve similar patterns for failed recall tasks

### Experiment 5: Interface Prototypes

Based on these findings, design:
- Storage trigger (Hebbian strength threshold)
- Retrieval strategy (semantic search on stored patterns)
- Integration pattern (bidirectional Hebbian-memory interface)

---

**Status**: Experiment 3 Complete ✓

**Key Finding**: BDH {('excels at pattern-based tasks but needs memory for exact recall' if success_rates['fact_recall'] <= 0.5 else 'handles both reasoning and recall well')}

**Next**: Experiment 4 - Hebbian-Triggered Storage Test
"""

report_file = EXPERIMENTS_DIR / "REASONING_VS_MEMORY_ANALYSIS.md"
with open(report_file, 'w') as f:
    f.write(report)
print(f"✓ Report saved to {report_file}")

print("\n" + "="*80)
print("Experiment 3 Complete!")
print("="*80)
print("\nKey Findings:")
for category, rate in success_rates.items():
    status = "✓ GOOD" if rate > 0.5 else "✗ POOR"
    print(f"  {status} {category:20s}: {rate*100:5.1f}%")
print("\nNext: Experiment 4 (Hebbian-Triggered Storage)")
