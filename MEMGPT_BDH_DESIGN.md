# MemGPT-BDH: Biological Learning + Hierarchical Memory

## Vision

Combine BDH's **biological Hebbian learning** with MemGPT's **hierarchical memory architecture** to create the first memory-augmented language model with interpretable, brain-inspired dynamics.

## Why This is Novel

### What Exists Today
- **BDH (September 2024)**: Hebbian learning, sparse activations, no external memory
- **MemGPT (2023)**: Hierarchical memory for LLMs (GPT, Llama), but standard transformer attention
- **Our MemGPT prototype**: Complete Python implementation with PostgreSQL + pgvector

### What Doesn't Exist
- ❌ BDH with external memory system
- ❌ MemGPT with biological learning dynamics
- ❌ Conveyance measurements on Hebbian + memory systems

### Our Contribution
✅ **MemGPT-BDH**: First integration of hierarchical memory with biological learning
✅ **Conveyance Validation**: Measure D_eff, β on memory-augmented Hebbian synapses
✅ **Publishable**: Novel architecture + framework validation

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      MemGPT-BDH System                       │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  ┌──────────────────────────────────────────────────────┐  │
│  │         BDH Core (Biological Learning)                │  │
│  ├──────────────────────────────────────────────────────┤  │
│  │  • Hebbian synapses (xy_sparse = x * y)              │  │
│  │  • Sparse ReLU activations (~5% after training)      │  │
│  │  • RoPE attention (causal, local interactions)       │  │
│  │  • 6 layers × 256 dims × 4 heads                     │  │
│  └──────────────────────────────────────────────────────┘  │
│                          ▲                                   │
│                          │ (retrieved context)              │
│                          │                                   │
│  ┌──────────────────────────────────────────────────────┐  │
│  │       MemGPT Memory System (External Memory)          │  │
│  ├──────────────────────────────────────────────────────┤  │
│  │  1. System Memory                                     │  │
│  │     - BDH configuration & task instructions           │  │
│  │     - Immutable metadata                              │  │
│  │                                                        │  │
│  │  2. Working Memory (Editable Facts)                   │  │
│  │     - Current conversation state                      │  │
│  │     - Active concepts from BDH synapses               │  │
│  │     - Key: Synapse activation → Working memory        │  │
│  │                                                        │  │
│  │  3. FIFO Queue (Recent History)                       │  │
│  │     - Recent tokens/sequences                         │  │
│  │     - Auto-overflow to Archival                       │  │
│  │     - BDH sees this as immediate context              │  │
│  │                                                        │  │
│  │  4. Archival Storage (Long-term Memory)               │  │
│  │     - PostgreSQL + pgvector (768-dim embeddings)      │  │
│  │     - Stores: Important sequences, patterns           │  │
│  │     - Retrieval: Semantic search via BDH embeddings   │  │
│  │     - Key: Store when Hebbian products are strong!    │  │
│  └──────────────────────────────────────────────────────┘  │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

## Key Integration Points

### 1. Memory-Aware Forward Pass

```python
class MemGPTBDH(InstrumentedBDH):
    def __init__(self, config, memory_manager):
        super().__init__(config)
        self.memory = memory_manager  # MemGPT hierarchy

    def forward(self, idx, targets=None):
        # Standard BDH forward pass
        x = self.embed(idx).unsqueeze(1)
        x = self.ln(x)

        # NEW: Retrieve relevant memories before processing
        retrieved = self.memory.retrieve_archival(
            query_embedding=x.mean(dim=2),  # Average token embeddings
            top_k=5
        )

        # NEW: Inject retrieved context into working memory
        if retrieved:
            context_emb = self.encode_memories(retrieved)
            x = torch.cat([context_emb, x], dim=2)  # Prepend context

        # BDH layers with Hebbian learning
        for level in range(self.config.n_layer):
            x_latent = x @ self.encoder
            x_sparse = F.relu(x_latent)

            # ... standard BDH attention ...

            xy_sparse = x_sparse * y_sparse  # Hebbian strengthening

            # NEW: Store strongly activated patterns in archival
            if self.should_store(xy_sparse):
                self.memory.insert_archival(
                    content=self.decode_sequence(x),
                    embedding=x.mean(dim=2).detach(),
                    metadata={'hebbian_strength': xy_sparse.max().item()}
                )

            # ... continue BDH ...

        return logits, loss
```

### 2. Hebbian Memory Storage Trigger

**Hypothesis**: Strong Hebbian products = important information worth storing

```python
def should_store(self, xy_sparse):
    """
    Store in archival when:
    - Hebbian product exceeds threshold (top 5% of activations)
    - Pattern is novel (not similar to existing memories)
    """
    hebbian_strength = xy_sparse.max().item()
    threshold = self.hebbian_threshold  # e.g., 95th percentile

    if hebbian_strength > threshold:
        # Check novelty via semantic search
        similar = self.memory.search_archival(current_embedding, top_k=1)
        if not similar or cosine_sim(similar[0], current) < 0.9:
            return True
    return False
```

### 3. Conveyance Measurement Integration

```python
def measure_conveyance_properties(model, memory_manager):
    """
    Extract Conveyance Framework metrics from MemGPT-BDH
    """
    # 1. Extract synapse matrices
    synapses = model.get_synapse_matrices()

    # 2. Extract archival memory embeddings
    archival_embeds = memory_manager.get_all_embeddings()

    # 3. Compute D_eff on synapses (internal memory)
    D_eff_synapses = compute_effective_dimensionality(synapses['encoder'])

    # 4. Compute D_eff on archival (external memory)
    D_eff_archival = compute_effective_dimensionality(archival_embeds)

    # 5. Compute β (collapse indicator)
    beta_synapses = compute_collapse_indicator(synapses['encoder'])
    beta_archival = compute_collapse_indicator(archival_embeds)

    # 6. Measure information transfer (internal → external)
    conveyance = compute_bilateral_conveyance(
        internal_rep=synapses,
        external_rep=archival_embeds
    )

    return {
        'D_eff_internal': D_eff_synapses,
        'D_eff_external': D_eff_archival,
        'beta_internal': beta_synapses,
        'beta_external': beta_archival,
        'conveyance': conveyance,
    }
```

## Experimental Design

### Baseline: BDH Only (No External Memory)
- Train BDH on Shakespeare (1000 iters) ✓ **Already complete!**
- Measure: Activation sparsity, synapse matrices, D_eff, β
- **Result**: We have this data now!

### Experiment 1: MemGPT-BDH (With External Memory)
- Same training setup (Shakespeare, 1000 iters)
- Add MemGPT memory retrieval + storage
- Measure: Same metrics + memory retrieval effectiveness

### Experiment 2: Structured vs Random Memory
- **Structured**: Shakespeare (coherent patterns)
- **Random**: Shuffled Shakespeare (same bytes, no structure)
- **Hypothesis**: Structured → stronger Hebbian synapses → higher D_eff
- **Test Conveyance**: Does structure improve information transfer?

### Experiment 3: Long-Context Reasoning
- Task: Answer questions about Shakespeare plays
- BDH-only: Limited by context window (512 tokens)
- MemGPT-BDH: Retrieve relevant passages from archival
- **Measure**:
  - Accuracy on long-context questions
  - Hebbian synapse patterns during retrieval
  - D_eff evolution with memory augmentation

## Implementation Plan

### Phase 1: Core Integration (Week 1)
- [ ] Port MemGPT memory manager to BDH project
- [ ] Implement memory-aware BDH forward pass
- [ ] Add Hebbian storage triggers
- [ ] Validate: BDH training works with memory enabled

### Phase 2: Conveyance Instrumentation (Week 1)
- [ ] Extract embeddings from BDH layers
- [ ] Compute D_eff, β on synapses and memories
- [ ] Measure bilateral conveyance (internal ↔ external)
- [ ] Create visualization scripts

### Phase 3: Experiments (Week 2)
- [ ] Experiment 1: MemGPT-BDH baseline
- [ ] Experiment 2: Structured vs random memory
- [ ] Experiment 3: Long-context reasoning
- [ ] Collect all Conveyance metrics

### Phase 4: Analysis & Publication (Week 3-4)
- [ ] Analyze results, create figures
- [ ] Write paper: "MemGPT-BDH: Biological Learning with Hierarchical Memory"
- [ ] Include Conveyance Framework validation
- [ ] Submit to arXiv, target NeurIPS/ICLR workshop

## Why This Will Work

### Technical Feasibility
- ✅ BDH working and instrumented
- ✅ MemGPT prototype complete (145 tests passing)
- ✅ PostgreSQL + pgvector ready
- ✅ 3x A6000 GPUs for training

### Scientific Contribution
- **Novel**: First Hebbian + hierarchical memory
- **Measurable**: Conveyance metrics + sparsity analysis
- **Biological**: More brain-like than transformers
- **Practical**: Better long-context reasoning

### Timing Window
- BDH paper: September 2024 (1 month old)
- Burn port memory: TODO (not started)
- Our window: **NOW** (January-April 2025)

## Success Metrics

### System Performance
- [ ] MemGPT-BDH trains successfully
- [ ] Memory retrieval improves long-context tasks
- [ ] Hebbian synapses become more specialized with memory

### Conveyance Validation
- [ ] D_eff higher with structured memory vs random
- [ ] β lower (less collapse) with memory augmentation
- [ ] Measurable conveyance between internal/external representations

### Publication Quality
- [ ] Novel architecture (no prior work)
- [ ] Strong empirical results
- [ ] Theoretical grounding (Conveyance Framework)
- [ ] Reproducible (open-source code)

## Next Steps

1. **Immediate**: Wait for training to complete, analyze results
2. **Today**: Start porting MemGPT memory manager to BDH project
3. **This Week**: Implement Phase 1 (core integration)
4. **Next Week**: Run experiments, collect Conveyance data
5. **Month 1**: Paper draft, submit to arXiv

---

**This is the contribution.** First biological learning + hierarchical memory, measured with Conveyance Framework, published before anyone else thinks of it.
