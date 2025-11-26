"""
Pedagogy Primitive Schema for BDH Training

This defines the SINGLE SOURCE OF TRUTH for training strategies.
All training scripts MUST save this metadata to checkpoints.
All visualization/analysis tools MUST read this to understand training approach.

Design Philosophy: "Define primitives correctly first, grow compositionally"
- Training scripts: Create and save pedagogy metadata
- Checkpoints: Store pedagogy as first-class data
- Dashboard/Analysis: Read pedagogy, never assume
- NO BYPASS: All features flow through this primitive

Created: 2025-11-03
"""

from dataclasses import dataclass, asdict
from typing import Optional, Dict, Any, Literal
import json


@dataclass
class Layer0Constraint:
    """
    Layer 0 brainstem constraint configuration.

    The "256 center neurons" constraint that forces all information through
    a bottleneck at Layer 0, mimicking biological brainstem architecture.
    """
    enabled: bool = False
    """Whether Layer 0 constraint is active"""

    center_neurons: int = 256
    """Number of neurons constrained at layer 0 (default: 256)"""

    strategy: Literal["hard_zero", "soft_penalty", "gradual_anneal"] = "hard_zero"
    """
    Constraint enforcement strategy:
    - hard_zero: Zero out gradients for non-center neurons
    - soft_penalty: L1/L2 penalty on non-center activations
    - gradual_anneal: Gradually tighten constraint over training
    """

    penalty_weight: float = 0.0
    """Penalty weight for soft_penalty strategy"""

    anneal_schedule: Optional[str] = None
    """Annealing schedule for gradual_anneal (e.g., 'linear', 'cosine')"""


@dataclass
class CurriculumStrategy:
    """
    Curriculum learning configuration.

    Defines how training data is presented over time (e.g., easy→hard,
    uniform sampling, curriculum cycling for grokking).
    """
    enabled: bool = False
    """Whether curriculum learning is active"""

    type: Literal["uniform", "progressive", "cyclic", "adaptive"] = "uniform"
    """
    Curriculum type:
    - uniform: All data sampled uniformly throughout training
    - progressive: Start easy, gradually increase difficulty
    - cyclic: Cycle through curriculum multiple times (for grokking)
    - adaptive: Adjust based on performance
    """

    levels: Optional[Dict[str, Any]] = None
    """
    Curriculum levels definition (if applicable).
    E.g., {"0": {"name": "Foundations", ...}, "1": {"name": "Early Literacy", ...}}
    """

    cycle_count: int = 0
    """Number of curriculum cycles completed (for cyclic type)"""

    convergence_threshold: float = 0.95
    """Convergence threshold for moving to next level (for progressive/cyclic)"""


@dataclass
class PedagogyPrimitive:
    """
    Complete pedagogy primitive - the single source of truth for training approach.

    This structure MUST be saved to every checkpoint and config.json.
    Visualizations and analysis tools MUST read this to understand training.

    Example usage in training script:
        pedagogy = PedagogyPrimitive(
            name="Phase 2 Grokking Study",
            description="Curriculum cycling to induce grokking",
            layer0_constraint=Layer0Constraint(enabled=False),
            curriculum=CurriculumStrategy(
                enabled=True,
                type="cyclic",
                levels=curriculum_levels,
                convergence_threshold=0.95
            )
        )

        # Save to checkpoint
        torch.save({
            'pedagogy': pedagogy.to_dict(),
            'model_state_dict': model.state_dict(),
            ...
        }, checkpoint_path)

        # Save to config.json
        config['pedagogy'] = pedagogy.to_dict()
    """

    name: str
    """Human-readable name for this pedagogy approach"""

    description: str
    """Detailed description of training strategy"""

    layer0_constraint: Layer0Constraint
    """Layer 0 brainstem constraint configuration"""

    curriculum: CurriculumStrategy
    """Curriculum learning strategy"""

    training_approach: str = "standard"
    """
    High-level training approach descriptor:
    - "standard": Standard supervised learning
    - "grokking_detection": Training with grokking detection criteria
    - "curriculum_progressive": Progressive curriculum learning
    - "curriculum_cyclic": Cyclic curriculum for grokking induction
    """

    notes: Optional[str] = None
    """Additional notes about this pedagogy"""

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            'name': self.name,
            'description': self.description,
            'layer0_constraint': asdict(self.layer0_constraint),
            'curriculum': asdict(self.curriculum),
            'training_approach': self.training_approach,
            'notes': self.notes
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'PedagogyPrimitive':
        """Load from dictionary (e.g., from checkpoint or config.json)."""
        return cls(
            name=data['name'],
            description=data['description'],
            layer0_constraint=Layer0Constraint(**data['layer0_constraint']),
            curriculum=CurriculumStrategy(**data['curriculum']),
            training_approach=data.get('training_approach', 'standard'),
            notes=data.get('notes')
        )

    @classmethod
    def default_unconstrained(cls) -> 'PedagogyPrimitive':
        """
        Default pedagogy with no constraints or curriculum.

        Use this as fallback when loading old checkpoints that don't have
        pedagogy metadata.
        """
        return cls(
            name="Default (Unconstrained)",
            description="Standard training with no Layer 0 constraint or curriculum",
            layer0_constraint=Layer0Constraint(enabled=False),
            curriculum=CurriculumStrategy(enabled=False),
            training_approach="standard",
            notes="Fallback for checkpoints without pedagogy metadata"
        )

    def to_json(self, indent: int = 2) -> str:
        """Convert to JSON string."""
        return json.dumps(self.to_dict(), indent=indent)


# ============================================================================
# Helper Functions
# ============================================================================

def detect_pedagogy_from_checkpoint(checkpoint: Dict[str, Any],
                                    run_dir: Optional[Any] = None) -> PedagogyPrimitive:
    """
    Detect pedagogy from checkpoint or config.json.

    Priority:
    1. checkpoint['pedagogy'] (if exists)
    2. run_dir/config.json['pedagogy'] (if exists)
    3. Infer from checkpoint metadata (best effort)
    4. Return default_unconstrained() fallback

    Args:
        checkpoint: Loaded checkpoint dict
        run_dir: Path to run directory (optional, for loading config.json)

    Returns:
        PedagogyPrimitive instance
    """
    # Check checkpoint first
    if 'pedagogy' in checkpoint:
        return PedagogyPrimitive.from_dict(checkpoint['pedagogy'])

    # Check config.json in run directory
    if run_dir:
        from pathlib import Path
        config_path = Path(run_dir) / "config.json"
        if config_path.exists():
            with open(config_path, 'r') as f:
                config = json.load(f)
                if 'pedagogy' in config:
                    return PedagogyPrimitive.from_dict(config['pedagogy'])

    # Try to infer from checkpoint metadata (best effort)
    # TODO: Add heuristics if needed (e.g., detect grokking criteria → infer pedagogy type)

    # Fallback: return default unconstrained
    return PedagogyPrimitive.default_unconstrained()


# ============================================================================
# Examples
# ============================================================================

def example_phase2_grokking_pedagogy() -> PedagogyPrimitive:
    """Example: Phase 2 Grokking Study pedagogy."""
    return PedagogyPrimitive(
        name="Phase 2 Grokking Study",
        description="Curriculum cycling with uniform sampling to induce grokking phase transition",
        layer0_constraint=Layer0Constraint(enabled=False),
        curriculum=CurriculumStrategy(
            enabled=True,
            type="cyclic",
            levels={
                "0": {"name": "Level 0: Foundations", "difficulty": 1},
                "1": {"name": "Level 1: Early Literacy", "difficulty": 2},
                "2": {"name": "Level 2: Structured Learning", "difficulty": 3},
                "3": {"name": "Level 3: Advanced Literacy", "difficulty": 4},
                "4": {"name": "Level 4: Synthesis", "difficulty": 5},
                "5": {"name": "Level 5: Mastery", "difficulty": 6}
            },
            convergence_threshold=0.95
        ),
        training_approach="grokking_detection"
    )


def example_layer0_constrained_pedagogy() -> PedagogyPrimitive:
    """Example: Layer 0 constrained brainstem architecture."""
    return PedagogyPrimitive(
        name="Layer 0 Constrained Brainstem",
        description="256 center neurons at Layer 0, forcing information through bottleneck",
        layer0_constraint=Layer0Constraint(
            enabled=True,
            center_neurons=256,
            strategy="hard_zero"
        ),
        curriculum=CurriculumStrategy(enabled=False),
        training_approach="standard",
        notes="Mimics biological brainstem architecture with tight information bottleneck"
    )


if __name__ == "__main__":
    # Demo usage
    print("=== Pedagogy Primitive Examples ===\n")

    print("1. Phase 2 Grokking Study:")
    phase2 = example_phase2_grokking_pedagogy()
    print(phase2.to_json())

    print("\n2. Layer 0 Constrained:")
    layer0 = example_layer0_constrained_pedagogy()
    print(layer0.to_json())

    print("\n3. Default Unconstrained:")
    default = PedagogyPrimitive.default_unconstrained()
    print(default.to_json())
