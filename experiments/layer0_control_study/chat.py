#!/usr/bin/env python3
"""
Simple chat interface to test the trained BDH model.

Usage:
    python chat.py --checkpoint runs/run_20251104_194752/checkpoints/checkpoint_iter_3644.pt
"""

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

# Add paths
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from bdh import BDH, BDHConfig


def load_model(checkpoint_path: Path, device: str = 'cuda:0'):
    """Load trained model from checkpoint."""
    print(f"Loading checkpoint: {checkpoint_path}")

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

    print(f"Model loaded: {config.n_layer}L × {config.n_embd}D × {config.n_head}H")
    print(f"Layer 0 constraint: {config.layer0_constraint_enabled}")
    print(f"Iteration: {checkpoint['iteration']}")
    print(f"Loss: {checkpoint.get('loss', 'N/A')}")

    return model, config


def generate_text(model, config, prompt: str, max_tokens: int = 100, temperature: float = 0.8, device: str = 'cuda:0'):
    """Generate text from prompt."""
    # Encode prompt (byte-level)
    prompt_bytes = prompt.encode('utf-8', errors='ignore')
    input_ids = torch.tensor(list(prompt_bytes), dtype=torch.long).unsqueeze(0).to(device)

    print(f"\nPrompt ({len(prompt_bytes)} bytes): {prompt}")
    print("=" * 60)
    print("Generated text:")
    print(prompt, end='', flush=True)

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

            # Decode and print
            token_byte = next_token.item()
            generated_tokens.append(token_byte)

            # Try to decode (handle UTF-8 multi-byte sequences)
            try:
                char = bytes([token_byte]).decode('utf-8')
                print(char, end='', flush=True)
            except UnicodeDecodeError:
                # Part of multi-byte sequence, will decode later
                pass

            # Stop on newline (optional)
            # if token_byte == ord('\n'):
            #     break

    print("\n" + "=" * 60)

    # Decode full generated sequence
    try:
        generated_text = bytes(generated_tokens).decode('utf-8', errors='ignore')
        return generated_text
    except:
        return "[Unable to decode]"


def chat_loop(model, config, device: str = 'cuda:0'):
    """Interactive chat loop."""
    print("\n" + "=" * 60)
    print("BDH CHAT INTERFACE")
    print("=" * 60)
    print("Commands:")
    print("  /quit or /exit - Exit")
    print("  /temp <float>  - Set temperature (default: 0.8)")
    print("  /tokens <int>  - Set max tokens (default: 100)")
    print("=" * 60)

    temperature = 0.8
    max_tokens = 100

    while True:
        try:
            prompt = input("\nYou: ").strip()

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

            # Generate
            generate_text(model, config, prompt, max_tokens=max_tokens, temperature=temperature, device=device)

        except KeyboardInterrupt:
            print("\n\nInterrupted. Use /quit to exit.")
            continue
        except Exception as e:
            print(f"\nError: {e}")
            continue


def main():
    parser = argparse.ArgumentParser(description="Chat with trained BDH model")

    parser.add_argument(
        '--checkpoint',
        type=str,
        default='runs/run_20251104_194752/checkpoints/checkpoint_iter_3644.pt',
        help='Path to checkpoint file'
    )

    parser.add_argument(
        '--device',
        type=str,
        default='cuda:0',
        help='Device to run on (default: cuda:0)'
    )

    parser.add_argument(
        '--prompt',
        type=str,
        default=None,
        help='Single prompt (non-interactive mode)'
    )

    parser.add_argument(
        '--max-tokens',
        type=int,
        default=100,
        help='Max tokens to generate (default: 100)'
    )

    parser.add_argument(
        '--temperature',
        type=float,
        default=0.8,
        help='Sampling temperature (default: 0.8)'
    )

    args = parser.parse_args()

    # Load model
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        print(f"ERROR: Checkpoint not found: {checkpoint_path}")
        return

    model, config = load_model(checkpoint_path, device=args.device)

    # Single prompt or interactive
    if args.prompt:
        generate_text(model, config, args.prompt, max_tokens=args.max_tokens, temperature=args.temperature, device=args.device)
    else:
        chat_loop(model, config, device=args.device)


if __name__ == "__main__":
    main()
