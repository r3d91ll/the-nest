"""
Hebbian-Triggered Memory Storage Prototype

Based on Neuron 1763 analysis:
- Layer 1, Head 2, Neuron 1763 = Contextual boundary detector
- Fires strongly (>50) on semantically important boundaries
- 318 strong fires vs 2287 weak fires (0.93% selectivity)

This prototype:
1. Monitors Neuron 1763 activations during inference
2. Stores text chunks when activation > threshold
3. Organizes chunks by boundary strength
4. Enables semantic retrieval (future: integrate with Pallas-Athena)

Usage:
    python hebbian_memory_prototype.py --input sample_text.txt --threshold 50
"""

import numpy as np
import torch
import json
from pathlib import Path
from collections import defaultdict
from typing import List, Dict, Any
import argparse

from bdh_instrumented import InstrumentedBDH, BDHConfig

# Configuration
LAYER_IDX = 1
HEAD_IDX = 2
NEURON_ID = 1763
DEFAULT_THRESHOLD = 50.0

class HebbianMemoryStore:
    """Simple memory store triggered by Hebbian activations"""

    def __init__(self, threshold: float = DEFAULT_THRESHOLD):
        self.threshold = threshold
        self.chunks = []
        self.statistics = {
            'total_positions': 0,
            'total_fires': 0,
            'chunks_stored': 0,
            'max_activation': 0.0,
            'avg_chunk_length': 0.0,
        }

    def process_sequence(
        self,
        model: InstrumentedBDH,
        tokens: torch.Tensor,
        device: str = "cuda"
    ) -> List[Dict[str, Any]]:
        """
        Process a sequence and store chunks based on Neuron 1763 activations

        Args:
            model: Instrumented BDH model
            tokens: Input token tensor (B, T)
            device: Device to run on

        Returns:
            List of stored chunks
        """
        model.enable_capture()
        model.eval()

        # Clear previous captures
        model.internals = {
            'x_sparse': [],
            'xy_sparse': [],
            'embeddings': [],
            'layer_outputs': [],
            'synapse_usage': [],
        }

        # Forward pass
        with torch.no_grad():
            logits, loss = model(tokens, None)

        # Extract Neuron 1763 activations
        xy_sparse = model.internals['xy_sparse'][LAYER_IDX]  # (B, nh, T, N)
        neuron_acts = xy_sparse[:, HEAD_IDX, :, NEURON_ID].cpu().numpy()  # (B, T)

        # Process each sequence in batch
        input_tokens = tokens.cpu().numpy()
        B, T = neuron_acts.shape

        self.statistics['total_positions'] += B * T

        for b in range(B):
            chunk_start = 0

            for t in range(T):
                activation = neuron_acts[b, t]

                # Update statistics
                if activation > 0:
                    self.statistics['total_fires'] += 1
                self.statistics['max_activation'] = max(
                    self.statistics['max_activation'],
                    float(activation)
                )

                # Check if we should store
                if activation > self.threshold:
                    # Extract chunk
                    chunk_tokens = input_tokens[b, chunk_start:t+1]
                    chunk_text = self._decode_tokens(chunk_tokens)

                    # Get context
                    context_before_start = max(0, chunk_start - 5)
                    context_before = input_tokens[b, context_before_start:chunk_start]

                    context_after_end = min(T, t + 6)
                    context_after = input_tokens[b, t+1:context_after_end]

                    # Store chunk
                    chunk = {
                        'chunk_id': len(self.chunks),
                        'text': chunk_text,
                        'tokens': chunk_tokens.tolist(),
                        'start_position': int(chunk_start),
                        'end_position': int(t),
                        'length': int(t - chunk_start + 1),
                        'boundary_activation': float(activation),
                        'boundary_token': int(input_tokens[b, t]),
                        'boundary_char': self._decode_tokens([input_tokens[b, t]]),
                        'context_before': self._decode_tokens(context_before),
                        'context_after': self._decode_tokens(context_after),
                    }

                    self.chunks.append(chunk)
                    self.statistics['chunks_stored'] += 1

                    # Reset chunk start
                    chunk_start = t + 1

            # Store final chunk if any remaining tokens
            if chunk_start < T:
                final_chunk_tokens = input_tokens[b, chunk_start:T]
                final_chunk = {
                    'chunk_id': len(self.chunks),
                    'text': self._decode_tokens(final_chunk_tokens),
                    'tokens': final_chunk_tokens.tolist(),
                    'start_position': int(chunk_start),
                    'end_position': int(T - 1),
                    'length': int(T - chunk_start),
                    'boundary_activation': 0.0,  # No boundary, end of sequence
                    'boundary_token': None,
                    'boundary_char': '<END>',
                    'context_before': '',
                    'context_after': '',
                }
                self.chunks.append(final_chunk)
                self.statistics['chunks_stored'] += 1

        model.disable_capture()

        # Compute average chunk length
        if self.statistics['chunks_stored'] > 0:
            self.statistics['avg_chunk_length'] = np.mean([
                chunk['length'] for chunk in self.chunks
            ])

        return self.chunks

    def _decode_tokens(self, tokens):
        """Decode token array to text"""
        try:
            return bytes(tokens).decode('utf-8', errors='replace')
        except:
            return repr(tokens)

    def get_statistics(self) -> Dict[str, Any]:
        """Get storage statistics"""
        fire_rate = 0.0
        if self.statistics['total_positions'] > 0:
            fire_rate = self.statistics['total_fires'] / self.statistics['total_positions'] * 100

        return {
            **self.statistics,
            'fire_rate_pct': fire_rate,
            'threshold': self.threshold,
        }

    def export_chunks(self, filepath: Path):
        """Export chunks to JSON"""
        data = {
            'chunks': self.chunks,
            'statistics': self.get_statistics(),
            'config': {
                'layer': LAYER_IDX,
                'head': HEAD_IDX,
                'neuron': NEURON_ID,
                'threshold': self.threshold,
            }
        }

        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)

        return filepath

    def print_summary(self):
        """Print summary of stored chunks"""
        stats = self.get_statistics()

        print("\n" + "="*80)
        print("Hebbian Memory Storage Summary")
        print("="*80)

        print(f"\nStatistics:")
        print(f"  Total positions:     {stats['total_positions']}")
        print(f"  Total fires (>0):    {stats['total_fires']} ({stats['fire_rate_pct']:.2f}%)")
        print(f"  Strong fires (>{self.threshold}): {stats['chunks_stored']}")
        print(f"  Max activation:      {stats['max_activation']:.2f}")
        print(f"  Avg chunk length:    {stats['avg_chunk_length']:.1f} tokens")

        print(f"\nStored Chunks ({len(self.chunks)} total):")
        print("─" * 80)

        for i, chunk in enumerate(self.chunks[:10], 1):  # Show first 10
            print(f"\n{i}. Chunk {chunk['chunk_id']} ({chunk['length']} tokens)")
            print(f"   Boundary: '{chunk['boundary_char']}' (activation: {chunk['boundary_activation']:.2f})")
            print(f"   Text preview: {chunk['text'][:60]}...")
            print(f"   Context: ...{chunk['context_before']} | {chunk['boundary_char']} | {chunk['context_after']}...")

        if len(self.chunks) > 10:
            print(f"\n   ... and {len(self.chunks) - 10} more chunks")


def main():
    parser = argparse.ArgumentParser(description="Hebbian-triggered memory storage prototype")
    parser.add_argument('--input', type=str, default=None, help='Input text file')
    parser.add_argument('--threshold', type=float, default=DEFAULT_THRESHOLD, help='Activation threshold')
    parser.add_argument('--output', type=str, default='hebbian_memory_store.json', help='Output JSON file')
    parser.add_argument('--use-validation', action='store_true', help='Use validation dataset instead of file')
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model
    print("="*80)
    print("Hebbian-Triggered Memory Storage Prototype")
    print("="*80)

    print(f"\nConfiguration:")
    print(f"  Trigger Neuron: Layer {LAYER_IDX}, Head {HEAD_IDX}, Neuron {NEURON_ID}")
    print(f"  Threshold: {args.threshold}")
    print(f"  Device: {device}")

    BDH_CONFIG = BDHConfig(
        n_layer=6,
        n_embd=256,
        dropout=0.1,
        n_head=4,
        mlp_internal_dim_multiplier=128,
        vocab_size=256,
    )

    print("\nLoading trained model...")
    checkpoint = torch.load(Path("results/final_model.pt"), map_location=device)
    model = InstrumentedBDH(BDH_CONFIG).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"✓ Model loaded from step {checkpoint['step']}")

    # Prepare input
    if args.use_validation:
        print("\nUsing validation dataset...")
        from train_instrumented import get_batch
        x, y = get_batch("val")
        tokens = x
    elif args.input:
        print(f"\nLoading input from {args.input}...")
        with open(args.input, 'r') as f:
            text = f.read()
        # Convert to tokens
        byte_data = text.encode('utf-8')[:256]  # Limit to 256 tokens
        tokens = torch.tensor([b for b in byte_data], dtype=torch.long, device=device).unsqueeze(0)
    else:
        print("\nUsing sample text...")
        sample_text = """First Citizen:
Before we proceed any further, hear me speak.

All:
Speak, speak.

First Citizen:
You are all resolved rather to die than to famish?

All:
Resolved. resolved.

First Citizen:
First, you know Caius Marcius is chief enemy to the people.
"""
        byte_data = sample_text.encode('utf-8')
        tokens = torch.tensor([b for b in byte_data], dtype=torch.long, device=device).unsqueeze(0)

    print(f"  Input shape: {tokens.shape}")

    # Initialize memory store
    memory = HebbianMemoryStore(threshold=args.threshold)

    # Process sequence
    print("\nProcessing sequence...")
    chunks = memory.process_sequence(model, tokens, device=str(device))

    # Print summary
    memory.print_summary()

    # Export
    output_path = Path(args.output)
    print(f"\n{'='*80}")
    print("Exporting Results")
    print("="*80)
    memory.export_chunks(output_path)
    print(f"✓ Chunks exported to {output_path}")

    # Analysis
    print(f"\n{'='*80}")
    print("Analysis")
    print("="*80)

    activations = [chunk['boundary_activation'] for chunk in chunks if chunk['boundary_activation'] > 0]
    if activations:
        print(f"\nBoundary Activation Distribution:")
        print(f"  Min:    {np.min(activations):.2f}")
        print(f"  Max:    {np.max(activations):.2f}")
        print(f"  Mean:   {np.mean(activations):.2f}")
        print(f"  Median: {np.median(activations):.2f}")

    lengths = [chunk['length'] for chunk in chunks]
    print(f"\nChunk Length Distribution:")
    print(f"  Min:    {np.min(lengths)}")
    print(f"  Max:    {np.max(lengths)}")
    print(f"  Mean:   {np.mean(lengths):.1f}")
    print(f"  Median: {np.median(lengths):.1f}")

    print(f"\n{'='*80}")
    print("Prototype Complete!")
    print("="*80)
    print(f"\nKey Findings:")
    print(f"  • Stored {len(chunks)} chunks automatically")
    print(f"  • Avg chunk length: {np.mean(lengths):.1f} tokens")
    print(f"  • Boundary detector selectivity: {memory.statistics['chunks_stored']/memory.statistics['total_positions']*100:.2f}%")
    print(f"\nNext Steps:")
    print(f"  1. Integrate with Pallas-Athena PostgreSQL + pgvector")
    print(f"  2. Add semantic retrieval")
    print(f"  3. Test bidirectional memory-reasoning interface")


if __name__ == '__main__':
    main()
