# Reasoning Engine Experiments: Understanding BDH's Hebbian Synapses

**Goal**: Characterize what BDH's reasoning engine (Hebbian synapses) naturally encodes before designing memory integration

**Framework**: Prefrontal Cortex (reasoning patterns) vs Hippocampus (facts/memories)

**Date**: October 30-31, 2025

---

## Vision: Dual-Engine System

```
Reasoning Engine (BDH Synapses)    Storage Engine (Precise Memory)
─────────────────────────────      ────────────────────────────────
• Logic patterns                   • Facts
• Procedural knowledge             • Episodic experiences
• Reasoning rules                  • Context
• Fast, adaptive                   • Unlimited, precise
• Limited capacity                 • Searchable, structured
```

**Research Question**: What's the boundary? What goes where? How do they interface?

---

## Experiment 1: Hebbian Synapse Decoding

### **Goal**: Understand what strong Hebbian synapses encode

### **Hypothesis**
BDH's synapses encode **reasoning patterns** (logic, rules, procedures), not raw facts.

### **Method**

#### **1.1: Extract Strong Hebbian Pairs**

```python
# analyze_hebbian_patterns.py

import numpy as np
import torch
from bdh_instrumented import InstrumentedBDH, BDHConfig

# Load trained model
checkpoint = torch.load('results/final_model.pt')
model = InstrumentedBDH(BDH_CONFIG)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Run inference with capture enabled
test_texts = [
    "To be or not to be",
    "Romeo and Juliet",
    "The winter of our discontent",
    # Add more Shakespeare samples
]

model.enable_capture()
all_hebbian = []

for text in test_texts:
    tokens = encode(text)
    logits, _ = model(tokens)

    # Extract Hebbian products for each layer
    for layer_idx, xy_sparse in enumerate(model.internals['xy_sparse']):
        # xy_sparse shape: (B, nh, T, N)
        # Find top 1% strongest activations
        threshold = np.percentile(xy_sparse.numpy(), 99)
        strong_mask = xy_sparse > threshold

        all_hebbian.append({
            'layer': layer_idx,
            'text': text,
            'xy_sparse': xy_sparse.numpy(),
            'strong_indices': strong_mask.numpy(),
            'strength': xy_sparse.max().item(),
        })

# Save for analysis
np.save('results/hebbian_patterns.npy', all_hebbian)
```

#### **1.2: Pattern Analysis**

```python
# What triggers strong Hebbian activations?

patterns = []
for entry in all_hebbian:
    # Find which input tokens correlate with strong activations
    strong_positions = entry['strong_indices'].any(axis=(0,1))  # (T,)

    # Decode tokens at those positions
    strong_tokens = decode_tokens(tokens[strong_positions])

    patterns.append({
        'tokens': strong_tokens,
        'strength': entry['strength'],
        'layer': entry['layer'],
    })

# Cluster patterns: Are they syntactic? Semantic? Sequential?
# Examples:
# - Syntactic: "to be", verb patterns, punctuation
# - Semantic: Character names, themes, concepts
# - Sequential: Common phrase patterns, rhyme schemes
```

#### **1.3: Synapse Weight Analysis**

```python
# Load synapse matrices
synapses = np.load('results/final_synapses.npz')
encoder = synapses['encoder']  # (nh, D, N)
decoder = synapses['decoder']  # (nh*N, D)

# Find highest-magnitude weights
top_k = 100
encoder_flat = encoder.reshape(-1, encoder.shape[-1])
top_weights = np.argsort(np.abs(encoder_flat).max(axis=1))[-top_k:]

# For each strong synapse:
# 1. What input features activate it?
# 2. What output features does it produce?
# 3. Can we interpret its "function"?
```

### **Expected Outcomes**

**Pattern A: Syntactic Rules**
- Strong activations on grammatical patterns
- "to be", "not to", subject-verb agreement
- **Interpretation**: Synapses encode syntax rules

**Pattern B: Semantic Clusters**
- Strong activations on related concepts
- Character names together, locations together
- **Interpretation**: Synapses form concept clusters

**Pattern C: Sequential Patterns**
- Strong activations on common sequences
- Phrase completions, idioms
- **Interpretation**: Synapses encode procedural patterns

**Pattern D: Context-Dependent**
- Different patterns in different contexts
- **Interpretation**: Synapses adapt to context (might need memory!)

### **Deliverables**

- `analyze_hebbian_patterns.py` - Pattern extraction script
- `results/hebbian_patterns.npy` - Extracted patterns
- `HEBBIAN_ANALYSIS.md` - Interpretation of findings
- Visualization: Heatmaps of strong synapses, pattern clusters

---

## Experiment 2: Reasoning vs Memorization

### **Goal**: Test what BDH naturally handles well vs poorly

### **Hypothesis**
BDH excels at **reasoning** (logic, patterns) but fails at **memorization** (exact facts, long-term retention).

### **Method**

#### **2.1: Logic Puzzles (Reasoning Test)**

```python
# Test: Can BDH solve logic puzzles using its synaptic patterns?

logic_tasks = [
    # Syllogisms
    "All men are mortal. Socrates is a man. Therefore, Socrates is ___",

    # Boolean logic
    "If A then B. If B then C. If A, then ___",

    # Pattern completion
    "2, 4, 6, 8, ___",

    # Negation
    "It is not true that the sky is not blue. The sky is ___",
]

# Test model's ability to complete these
# Measure: Accuracy on logic tasks
```

#### **2.2: Fact Recall (Memorization Test)**

```python
# Test: Can BDH remember specific facts?

fact_tasks = [
    # Inject fact, test recall
    "Remember: The capital of France is Paris.",
    # ... 500 tokens later ...
    "What is the capital of France? ___",

    # Multiple facts
    "Alice likes apples. Bob likes bananas. Charlie likes cherries.",
    # ... 500 tokens later ...
    "What does Bob like? ___",

    # Context-dependent facts
    "In project A, function foo returns 42.",
    "In project B, function foo returns 99.",
    # ... 100 tokens later ...
    "In project A, foo returns ___",
]

# Measure: Recall accuracy vs distance (tokens since fact)
```

#### **2.3: Multi-Hop Reasoning with Facts**

```python
# Test: Can BDH combine reasoning + fact storage?

multihop_tasks = [
    # Setup facts
    "X implies Y. Y implies Z. W implies X.",
    # Reasoning question (requires holding facts + logic)
    "If W is true, what can we conclude about Z? ___",

    # Longer chain
    "A is connected to B. B is connected to C. C is connected to D.",
    "To get from A to D, you must pass through ___ and ___",
]

# Measure: Does performance degrade with chain length?
```

### **Expected Outcomes**

**Reasoning Tasks**: ✓ High accuracy
- BDH's synapses encode logic patterns
- Can apply rules automatically

**Memorization Tasks**: ✗ Poor accuracy
- Facts decay beyond context window
- Interference from new input

**Multi-Hop Tasks**: △ Mixed results
- Simple chains: OK (within context)
- Long chains: Fail (exceeds working memory)

### **Deliverables**

- `test_reasoning_vs_memory.py` - Test suite
- `results/reasoning_memory_comparison.json` - Results
- `REASONING_CAPABILITIES.md` - Analysis of strengths/weaknesses

---

## Experiment 3: Failure Mode Analysis

### **Goal**: Identify specific cases where BDH needs external memory

### **Hypothesis**
BDH fails when tasks require:
1. Long-term fact retention (beyond context window)
2. Exact recall (not approximate patterns)
3. Context separation (project A vs project B)

### **Method**

#### **3.1: Long-Term Retention Test**

```python
# Inject fact, measure decay over distance

test_cases = [
    {
        'fact': "The magic number is 73",
        'distances': [10, 50, 100, 200, 500, 1000],  # tokens
        'question': "What is the magic number?",
    },
    {
        'fact': "Alice's favorite color is periwinkle",
        'distances': [10, 50, 100, 200, 500, 1000],
        'question': "What is Alice's favorite color?",
    },
]

# For each distance:
# 1. Insert fact
# 2. Generate N tokens of filler
# 3. Ask question
# 4. Measure: Exact recall? Approximate? Forgotten?

# Expected: Exponential decay with distance
# This shows need for persistent memory
```

#### **3.2: Exact vs Approximate Test**

```python
# Test precision requirements

exact_tasks = [
    # Numbers (require exact recall)
    "The password is 8473629. What is the password? ___",

    # Names (require exact spelling)
    "Dr. Wojciechowski prescribes medicine. Dr. ___ prescribes medicine.",

    # Quotes (require verbatim recall)
    "Remember this quote: 'To thine own self be true'",
    "The quote was: '___'",
]

approximate_tasks = [
    # Gist/paraphrase is OK
    "The story is about a brave knight fighting a dragon.",
    "The story involves a ___ battling a ___",

    # Concepts
    "Photosynthesis converts sunlight to energy.",
    "Photosynthesis is the process of ___",
]

# Measure:
# - Exact tasks: Does BDH fail? (synapses too approximate)
# - Approximate tasks: Does BDH succeed? (synaptic patterns sufficient)
```

#### **3.3: Context Separation Test**

```python
# Test: Can BDH maintain separate contexts?

context_tasks = [
    # Setup contexts
    "In Python, print() outputs text.",
    "In JavaScript, console.log() outputs text.",
    # ... interleaved content ...
    "In Python, to output text you use ___",
    "In JavaScript, to output text you use ___",

    # Multiple projects
    "Project Alpha uses MongoDB for database.",
    "Project Beta uses PostgreSQL for database.",
    "Project Gamma uses SQLite for database.",
    # ... interleaved ...
    "What database does Project Beta use? ___",
]

# Expected: Confusion/interference without explicit memory
# This shows need for structured, context-aware storage
```

### **Expected Outcomes**

**Long-Term Retention**: Exponential decay
- Facts forgotten beyond ~200-500 tokens
- **Memory need**: Persistent storage

**Exact vs Approximate**: Fails on exact
- Synapses encode approximate patterns, not verbatim
- **Memory need**: Precise digital storage

**Context Separation**: Interference
- Cannot maintain separate namespaces
- **Memory need**: Structured, tagged storage

### **Deliverables**

- `test_failure_modes.py` - Comprehensive test suite
- `results/failure_analysis.json` - Quantitative results
- `MEMORY_REQUIREMENTS.md` - What memory must provide

---

## Experiment 4: Hebbian-Triggered Storage

### **Goal**: Test if Hebbian strength signals importance for storage

### **Hypothesis**
Strong Hebbian activations (xy_sparse > threshold) correlate with:
1. Important reasoning steps
2. Novel patterns (worth remembering)
3. Context-dependent information

### **Method**

#### **4.1: Hebbian Strength During Different Tasks**

```python
# Measure xy_sparse during different task types

tasks = {
    'logic_reasoning': [
        "If A then B. If B then C. Therefore A implies C.",
    ],
    'fact_storage': [
        "Remember: The capital of France is Paris.",
    ],
    'pattern_completion': [
        "To be or not to be, that is the ___",
    ],
    'novel_information': [
        "Periwinkle is a shade of purple-blue.",  # Rare word
    ],
}

for task_type, examples in tasks.items():
    hebbian_strengths = []

    for text in examples:
        model.enable_capture()
        logits, _ = model(encode(text))

        for xy_sparse in model.internals['xy_sparse']:
            hebbian_strengths.append({
                'task': task_type,
                'max_strength': xy_sparse.max().item(),
                'mean_strength': xy_sparse.mean().item(),
                'sparsity': (xy_sparse > 0).float().mean().item(),
            })

# Analysis: Which tasks trigger strongest Hebbian?
# Hypothesis: Novel/important information → high strength
```

#### **4.2: Storage Trigger Calibration**

```python
# Find optimal threshold for storage trigger

thresholds = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]  # xy_sparse max values

for threshold in thresholds:
    # Simulate: Store when xy_sparse.max() > threshold
    stored_items = []

    for text in all_test_data:
        model.enable_capture()
        logits, _ = model(encode(text))

        for xy_sparse in model.internals['xy_sparse']:
            if xy_sparse.max() > threshold:
                stored_items.append({
                    'text': text,
                    'strength': xy_sparse.max().item(),
                })

    # Measure:
    # - Precision: Are stored items actually important?
    # - Recall: Are important items captured?
    # - Storage rate: How often does it trigger?
```

### **Expected Outcomes**

**Hebbian Strength Correlates With:**
- Novel information (high strength)
- Important reasoning steps (high strength)
- Common patterns (moderate strength)
- Filler text (low strength)

**Optimal Threshold:**
- Too low: Stores everything (noise)
- Too high: Misses important items
- Sweet spot: ~95th percentile (stores top 5%)

### **Deliverables**

- `analyze_hebbian_triggers.py` - Trigger analysis
- `results/storage_trigger_calibration.json` - Optimal thresholds
- `HEBBIAN_TRIGGERS.md` - Storage strategy design

---

## Experiment 5: Interface Design Prototypes

### **Goal**: Test different reasoning ↔ memory interfaces

### **Hypothesis**
Hebbian-aware bidirectional interface outperforms standard retrieval.

### **Method**

#### **5.1: Interface Variants**

**Variant A: RAG-Style (Baseline)**
```python
# Standard retrieval-augmented generation
def forward_with_rag(input_tokens):
    # 1. Encode query from input
    query = embed(input_tokens)

    # 2. Retrieve from memory
    results = memory.search(query, top_k=5)

    # 3. Prepend to input
    augmented_input = concat(results, input_tokens)

    # 4. Run BDH
    return model(augmented_input)
```

**Variant B: Hebbian-Triggered Retrieval**
```python
# Retrieve when Hebbian activation is strong
def forward_with_hebbian_retrieval(input_tokens):
    # 1. Run BDH, capture activations
    model.enable_capture()
    output = model(input_tokens)

    # 2. If Hebbian strength high → Retrieve
    if model.internals['xy_sparse'][-1].max() > threshold:
        # Extract current reasoning pattern
        pattern = model.internals['x_sparse'][-1]

        # 3. Retrieve related memories
        results = memory.search_by_pattern(pattern, top_k=3)

        # 4. Re-run with retrieved context
        augmented = concat(results, input_tokens)
        return model(augmented)

    return output
```

**Variant C: Bidirectional (Novel)**
```python
# Memory influences reasoning AND reasoning updates memory
def forward_with_bidirectional(input_tokens):
    # 1. Retrieve based on input
    query = embed(input_tokens)
    context = memory.search(query, top_k=5)

    # 2. Run BDH with context
    model.enable_capture()
    output = model(concat(context, input_tokens))

    # 3. Update memory based on Hebbian strength
    for layer_idx, xy_sparse in enumerate(model.internals['xy_sparse']):
        if xy_sparse.max() > storage_threshold:
            memory.store(
                content=input_tokens,
                importance=xy_sparse.max().item(),
                pattern=model.internals['x_sparse'][layer_idx],
                metadata={'layer': layer_idx}
            )

    return output
```

#### **5.2: Comparative Evaluation**

```python
# Test each variant on failure mode tasks

tasks = load_failure_mode_tests()  # From Experiment 3

results = {}
for variant in ['rag', 'hebbian_retrieval', 'bidirectional']:
    scores = {
        'long_term_retention': 0,
        'exact_recall': 0,
        'context_separation': 0,
    }

    for task in tasks:
        prediction = run_variant(variant, task)
        scores[task.category] += evaluate(prediction, task.answer)

    results[variant] = scores

# Compare: Which interface best addresses failure modes?
```

### **Expected Outcomes**

**RAG-Style**: Decent but generic
- Works for simple retrieval
- Doesn't leverage biological signals

**Hebbian-Triggered**: Better targeting
- Retrieves when reasoning needs help
- Reduces noise (only retrieves on high activation)

**Bidirectional**: Best performance
- Retrieval improves reasoning
- Reasoning improves memory (importance signals)
- Tight integration

### **Deliverables**

- `interface_variants.py` - All three implementations
- `test_interfaces.py` - Comparative evaluation
- `results/interface_comparison.json` - Performance data
- `INTERFACE_DESIGN.md` - Recommended architecture

---

## Timeline: Week 1 (Days 2-7)

### **Day 2 (Oct 31): Experiment 1 - Hebbian Decoding**
```
AM: Write analyze_hebbian_patterns.py
PM: Run analysis on trained model
Evening: Initial interpretation of patterns
```

### **Day 3 (Nov 1): Experiment 2 - Reasoning vs Memory**
```
AM: Create test_reasoning_vs_memory.py
PM: Run tests, collect results
Evening: Analyze strengths/weaknesses
```

### **Day 4 (Nov 2): Experiment 3 - Failure Modes**
```
AM: Write test_failure_modes.py
PM: Run comprehensive tests
Evening: Document memory requirements
```

### **Day 5 (Nov 3): Experiment 4 - Hebbian Triggers**
```
AM: Analyze Hebbian strength patterns
PM: Calibrate storage thresholds
Evening: Design storage strategy
```

### **Day 6 (Nov 4): Experiment 5 - Interface Prototypes**
```
AM: Implement 3 interface variants
PM: Run comparative tests
Evening: Analyze results
```

### **Day 7 (Nov 5): Integration & Decision**
```
AM: Review all experimental results
PM: Make architecture decision
Evening: Document chosen design
```

---

## Success Criteria

### **Week 1 Outcomes**

✅ **Understanding**: Clear picture of what synapses encode
✅ **Requirements**: Documented memory needs (failure modes)
✅ **Design**: Validated interface architecture
✅ **Decision**: Evidence-based choice of memory system

### **Deliverables**

**Analysis Documents**:
- `HEBBIAN_ANALYSIS.md` - What synapses encode
- `REASONING_CAPABILITIES.md` - Strengths/weaknesses
- `MEMORY_REQUIREMENTS.md` - What memory must provide
- `INTERFACE_DESIGN.md` - Chosen architecture

**Code**:
- `analyze_hebbian_patterns.py`
- `test_reasoning_vs_memory.py`
- `test_failure_modes.py`
- `analyze_hebbian_triggers.py`
- `interface_variants.py`

**Data**:
- `results/hebbian_patterns.npy`
- `results/reasoning_memory_comparison.json`
- `results/failure_analysis.json`
- `results/interface_comparison.json`

### **Decision Point (End of Week 1)**

Based on experiments, choose:

**Path A**: Custom Hebbian-Aware Memory
- If experiments show standard memory doesn't fit
- Design from scratch based on findings
- Paper: "Biological Memory Architecture for Hebbian Reasoning"

**Path B**: Adapted MemGPT
- If 4-tier hierarchy fits well
- Customize with Hebbian triggers
- Paper: "MemGPT-BDH: Hebbian-Aware Hierarchical Memory"

**Path C**: Minimal Memory (Retrieval Only)
- If simple RAG-style retrieval suffices
- Focus on reasoning engine optimization
- Paper: "Hebbian Reasoning with Retrieval Augmentation"

---

## Notes & Considerations

### **Biological Inspiration**

**Prefrontal Cortex**:
- Working memory (immediate context)
- Reasoning patterns (synaptic)
- Executive control

**Hippocampus**:
- Episodic memory (experiences)
- Consolidation (important → long-term)
- Context-dependent recall

**Our Advantage**: Digital precision in "hippocampus" (exact storage, structured metadata)

### **Key Questions to Answer**

1. **Boundary**: What's in synapses vs memory?
   - Current hypothesis: Patterns vs facts
   - Experiments 1-3 will validate

2. **Interface**: How do they communicate?
   - Current hypothesis: Hebbian strength signals importance
   - Experiments 4-5 will test

3. **Training**: How to learn the integration?
   - Train reasoning first (Done ✓)
   - Add memory second (Week 2)
   - Joint fine-tuning? (Week 3)

### **Flexibility**

This plan is a framework, not a rigid schedule. If early experiments reveal something unexpected:
- **Pivot**: Adjust later experiments based on findings
- **Deep dive**: Spend extra time on surprising results
- **Skip**: If question is answered early, move on

The goal is **understanding**, not just executing experiments.

---

**Status**: Ready to begin Day 2
**Next**: Experiment 1 - Decode Hebbian synapses
**Expected**: First insights by end of Day 2
