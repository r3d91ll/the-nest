# Quick BDH validation test
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from models.bdh import BDH, BDHConfig
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Small config for fast testing
config = BDHConfig(
    n_layer=2,
    n_embd=128,
    n_head=2,
    mlp_internal_dim_multiplier=64,
    vocab_size=256,
)

# Create model
model = BDH(config).to(device)
print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

# Test forward pass
batch_size = 4
seq_len = 64
x = torch.randint(0, 256, (batch_size, seq_len), device=device)
y = torch.randint(0, 256, (batch_size, seq_len), device=device)

print("Running forward pass...")
with torch.no_grad():
    logits, loss = model(x, y)
    print(f"Logits shape: {logits.shape}")
    print(f"Loss: {loss.item():.4f}")

# Test generation
print("\nTesting generation...")
prompt = torch.tensor([[ord('H'), ord('i')]], dtype=torch.long, device=device)
generated = model.generate(prompt, max_new_tokens=20, top_k=5)
assert generated.shape[0] == 1, f"Expected batch size 1, got {generated.shape[0]}"
assert generated.shape[1] == 22, f"Expected sequence length 22 (2 prompt + 20 generated), got {generated.shape[1]}"
generated_text = bytes(generated[0].cpu().numpy()).decode(errors='replace')
assert len(generated_text) > 0, "Generated text should not be empty"
print(f"Generated: {generated_text}")

print("\n✓ BDH architecture validated!")
