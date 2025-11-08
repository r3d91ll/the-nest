# Copyright 2025 Pathway Technology, Inc.

import dataclasses
import math

import torch
import torch.nn.functional as F
from torch import nn


@dataclasses.dataclass
class BDHConfig:
    n_layer: int = 6
    n_embd: int = 256
    dropout: float = 0.1
    n_head: int = 4
    mlp_internal_dim_multiplier: int = 128
    vocab_size: int = 256
    layer0_constraint_enabled: bool = True  # Layer 0: 256 neuron constraint
    layer0_strategy: str = "spiral"  # "spiral", "random", or "none"


def get_freqs(n, theta, dtype):
    def quantize(t, q=2):
        return (t / q).floor() * q

    return (
        1.0
        / (theta ** (quantize(torch.arange(0, n, 1, dtype=dtype)) / n))
        / (2 * math.pi)
    )


def generate_spiral_positions(n_positions: int, total_space: int) -> torch.Tensor:
    """
    Generate uniformly distributed positions for character primitives.

    Instead of a true 2D spiral (which requires 2D space), we create
    n_positions evenly distributed across the 1D neuron space.
    This ensures:
    - All 256 positions are unique
    - Equal spacing (geometric equality)
    - Centered distribution

    Args:
        n_positions: Number of positions to generate (256 for byte vocabulary)
        total_space: Total neuron space available (e.g., 8192)

    Returns:
        Tensor of shape (n_positions,) with neuron indices
    """
    # For 256 positions in 8192 space:
    # - Start at center
    # - Distribute evenly with spacing of ~32 neurons
    # - This ensures stable, non-overlapping primitive locations

    center = total_space // 2
    spacing = total_space / (n_positions + 1)  # +1 to leave margins

    positions = []
    for i in range(n_positions):
        # Evenly distribute from center
        # Alternating left-right to maintain center focus
        if i % 2 == 0:
            # Right side
            offset = (i // 2) * spacing
        else:
            # Left side
            offset = -((i // 2) + 1) * spacing

        pos = int(center + offset)
        pos = max(0, min(total_space - 1, pos))  # Clamp
        positions.append(pos)

    return torch.tensor(positions, dtype=torch.long)


class Attention(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        nh = config.n_head
        D = config.n_embd
        N = config.mlp_internal_dim_multiplier * D // nh
        self.freqs = torch.nn.Buffer(
            get_freqs(N, theta=2**16, dtype=torch.float32).view(1, 1, 1, N)
        )

    @staticmethod
    def phases_cos_sin(phases):
        phases = (phases % 1) * (2 * math.pi)
        phases_cos = torch.cos(phases)
        phases_sin = torch.sin(phases)
        return phases_cos, phases_sin

    @staticmethod
    def rope(phases, v):
        v_rot = torch.stack((-v[..., 1::2], v[..., ::2]), dim=-1).view(*v.size())
        phases_cos, phases_sin = Attention.phases_cos_sin(phases)
        return (v * phases_cos).to(v.dtype) + (v_rot * phases_sin).to(v.dtype)

    def forward(self, Q, K, V):
        assert self.freqs.dtype == torch.float32
        assert K is Q
        _, _, T, _ = Q.size()

        r_phases = (
            torch.arange(
                0,
                T,
                device=self.freqs.device,
                dtype=self.freqs.dtype,
            ).view(1, 1, -1, 1)
        ) * self.freqs
        QR = self.rope(r_phases, Q)
        KR = QR

        # Current attention
        scores = (QR @ KR.mT).tril(diagonal=-1)
        return scores @ V


class BDH(nn.Module):
    def __init__(self, config: BDHConfig):
        super().__init__()
        assert config.vocab_size is not None
        self.config = config
        nh = config.n_head
        D = config.n_embd
        N = config.mlp_internal_dim_multiplier * D // nh
        self.decoder = nn.Parameter(torch.zeros((nh * N, D)).normal_(std=0.02))
        self.encoder = nn.Parameter(torch.zeros((nh, D, N)).normal_(std=0.02))

        self.attn = Attention(config)

        self.ln = nn.LayerNorm(D, elementwise_affine=False, bias=False)
        self.embed = nn.Embedding(config.vocab_size, D)
        self.drop = nn.Dropout(config.dropout)
        self.encoder_v = nn.Parameter(torch.zeros((nh, D, N)).normal_(std=0.02))

        self.lm_head = nn.Parameter(
            torch.zeros((D, config.vocab_size)).normal_(std=0.02)
        )

        # Pre-compute spiral positions for Layer 0 constraint (if enabled)
        if config.layer0_constraint_enabled and config.layer0_strategy == "spiral":
            spiral_pos = generate_spiral_positions(256, N)
            self.register_buffer('layer0_spiral_positions', spiral_pos)
        else:
            self.layer0_spiral_positions = None

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        C = self.config

        B, T = idx.size()
        D = C.n_embd
        nh = C.n_head
        N = D * C.mlp_internal_dim_multiplier // nh

        x = self.embed(idx).unsqueeze(1)

        # actually helps with training
        x = self.ln(x)  # B, 1, T, D

        for level in range(C.n_layer):
            x_latent = x @ self.encoder

            x_sparse = F.relu(x_latent)  # B, nh, T, N

            # Layer 0 Primitive Constraint: Top-K neuron selection
            # Strategies: "spiral" (fixed geometry) or "random" (random neurons)
            # See LAYER0_CONSTRAINT_IMPLEMENTATION.md for details
            if level == 0 and C.layer0_constraint_enabled:
                if C.layer0_strategy == "spiral":
                    # Spiral: Fixed spatial mapping (byte value → spiral position)
                    # All primitives equally spaced, stable across iterations
                    mask = torch.zeros_like(x_sparse)
                    mask[..., self.layer0_spiral_positions] = 1.0
                    x_sparse = x_sparse * mask

                elif C.layer0_strategy == "random":
                    # Random: Top-K most activated neurons (changes each iteration)
                    # No spatial structure, baseline for comparison
                    # Select top 256 neurons per batch/head/timestep
                    B_dim, nh_dim, T_dim, N_dim = x_sparse.shape
                    topk_values, topk_indices = torch.topk(x_sparse, k=256, dim=-1)

                    # Create mask: only top-256 neurons can activate
                    mask = torch.zeros_like(x_sparse)
                    mask.scatter_(-1, topk_indices, 1.0)
                    x_sparse = x_sparse * mask

                # "none" or other strategies: no masking

            yKV = self.attn(
                Q=x_sparse,
                K=x_sparse,
                V=x,
            )
            yKV = self.ln(yKV)

            y_latent = yKV @ self.encoder_v
            y_sparse = F.relu(y_latent)
            xy_sparse = x_sparse * y_sparse  # B, nh, T, N

            xy_sparse = self.drop(xy_sparse)

            yMLP = (
                xy_sparse.transpose(1, 2).reshape(B, 1, T, N * nh) @ self.decoder
            )  # B, 1, T, D
            y = self.ln(yMLP)
            x = self.ln(x + y)

        logits = x.view(B, T, D) @ self.lm_head
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        for _ in range(max_new_tokens):
            idx_cond = idx
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < values[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx
