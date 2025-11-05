#!/usr/bin/env python3
"""
Dual chat interface to compare control vs experimental models.

Usage:
    python chat_compare.py
"""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

# Add paths
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from bdh import BDH, BDHConfig


def load_model(checkpoint_path: Path, device: str = 'cuda'):
    """Load trained model from checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Get config
    config = checkpoint['config']
    if isinstance(config, dict):
        config = BDHConfig(**config)

    # Create and load model
    model = BDH(config)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    return model, config, checkpoint


def generate_text(model, config, prompt: str, max_tokens: int = 100, temperature: float = 0.8, device: str = 'cuda'):
    """Generate text from prompt."""
    # Encode prompt (byte-level)
    prompt_bytes = prompt.encode('utf-8', errors='ignore')
    input_ids = torch.tensor(list(prompt_bytes), dtype=torch.long).unsqueeze(0).to(device)

    generated_tokens = []

    with torch.no_grad():
        for _ in range(max_tokens):
            # Take last 256 tokens (block size)
            context = input_ids[:, -256:] if input_ids.size(1) > 256 else input_ids

            # Forward pass
            logits, _ = model(context)

            # Get next token prediction (last position)
            next_token_logits = logits[0, -1, :] / temperature

            # Sample
            probs = F.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            # Append to context
            input_ids = torch.cat([input_ids, next_token.unsqueeze(0)], dim=1)

            # Save token
            token_byte = next_token.item()
            generated_tokens.append(token_byte)

    # Decode
    try:
        generated_text = bytes(generated_tokens).decode('utf-8', errors='replace')
        return generated_text
    except:
        return "[Unable to decode]"


def main():
    print("\n" + "=" * 80)
    print("BDH DUAL CHAT INTERFACE - Control vs Experimental Comparison")
    print("=" * 80)

    # Load both models
    control_checkpoint = Path("runs/run_20251104_194750/checkpoints/checkpoint_iter_4646.pt")
    experimental_checkpoint = Path("runs/run_20251104_194752/checkpoints/checkpoint_iter_3691.pt")  # 3692 corrupted

    if not control_checkpoint.exists():
        print(f"ERROR: Control checkpoint not found: {control_checkpoint}")
        return

    if not experimental_checkpoint.exists():
        print(f"ERROR: Experimental checkpoint not found: {experimental_checkpoint}")
        return

    print("\nLoading models...")
    print("  Control (GPU 0): No Layer 0 constraint")
    control_model, control_config, control_ckpt = load_model(control_checkpoint, device='cuda:0')

    print("  Experimental (GPU 1): Random 256 Layer 0 constraint")
    experimental_model, experimental_config, experimental_ckpt = load_model(experimental_checkpoint, device='cuda:1')

    print("\n" + "-" * 80)
    print("CONTROL MODEL:")
    print(f"  Architecture: {control_config.n_layer}L × {control_config.n_embd}D × {control_config.n_head}H")
    print(f"  Layer 0 constraint: {control_config.layer0_constraint_enabled}")
    print(f"  Final iteration: {control_ckpt['iteration']}")
    print(f"  Final loss: {control_ckpt.get('loss', 'N/A'):.4f}")

    print("\nEXPERIMENTAL MODEL:")
    print(f"  Architecture: {experimental_config.n_layer}L × {experimental_config.n_embd}D × {experimental_config.n_head}H")
    print(f"  Layer 0 constraint: {experimental_config.layer0_constraint_enabled}")
    print(f"  Final iteration: {experimental_ckpt['iteration']}")
    print(f"  Final loss: {experimental_ckpt.get('loss', 'N/A'):.4f}")

    print("\n" + "=" * 80)
    print("Commands:")
    print("  /quit or /exit - Exit")
    print("  /temp <float>  - Set temperature (default: 0.7)")
    print("  /tokens <int>  - Set max tokens (default: 100)")
    print("=" * 80)

    temperature = 0.7
    max_tokens = 100

    while True:
        try:
            prompt = input("\n📝 Prompt: ").strip()

            if not prompt:
                continue

            # Commands
            if prompt in ['/quit', '/exit']:
                print("Goodbye!")
                break

            if prompt.startswith('/temp '):
                try:
                    temperature = float(prompt.split()[1])
                    print(f"Temperature set to: {temperature}")
                except:
                    print("Usage: /temp <float>")
                continue

            if prompt.startswith('/tokens '):
                try:
                    max_tokens = int(prompt.split()[1])
                    print(f"Max tokens set to: {max_tokens}")
                except:
                    print("Usage: /tokens <int>")
                continue

            # Generate from both models
            print("\n" + "─" * 80)
            print("🔴 CONTROL (No Constraint):")
            print("─" * 80)
            print(prompt, end='', flush=True)
            control_output = generate_text(control_model, control_config, prompt,
                                          max_tokens=max_tokens, temperature=temperature, device='cuda:0')
            print(control_output)

            print("\n" + "─" * 80)
            print("🟢 EXPERIMENTAL (Random 256 Constraint):")
            print("─" * 80)
            print(prompt, end='', flush=True)
            experimental_output = generate_text(experimental_model, experimental_config, prompt,
                                               max_tokens=max_tokens, temperature=temperature, device='cuda:1')
            print(experimental_output)

            print("\n" + "=" * 80)

        except KeyboardInterrupt:
            print("\n\nInterrupted. Use /quit to exit.")
            continue
        except Exception as e:
            print(f"\nError: {e}")
            import traceback
            traceback.print_exc()
            continue


if __name__ == "__main__":
    main()
