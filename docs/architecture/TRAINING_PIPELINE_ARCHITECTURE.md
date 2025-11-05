# Training Pipeline Architecture - Foundational Primitives

**Date**: 2025-11-03
**Philosophy**: Build software like we build models - define correct primitives first, grow compositionally

## Core Principle

Just as the BDH model has:
- **Layer 0**: 256 constrained primitives (brainstem)
- **Layer 1+**: Compositional growth from those primitives

Our software must have:
- **Core Primitives**: Well-defined abstractions (foundation)
- **Features**: Compositional growth from those primitives

**Critical Rule**: Define primitives correctly NOW. Going back means a complete redo.

---

## Architectural Primitives (The "256 Neurons")

### 1. Experiment

**What it is**: First-class object representing a research hypothesis and its execution.

**Structure**:
```
experiments/{experiment_name}/
├── README.md                    # Hypothesis, methodology, design
├── NOTES.md                     # Lab notes, observations
├── lineage.json                 # Provenance, genealogy
├── code/                        # Training scripts
├── data/                        # Dataset references/symlinks
└── runs/
    └── {timestamp}/             # Single run per experiment
        ├── metrics.jsonl        # Training metrics stream
        ├── config.json          # Model + training config
        ├── checkpoints/         # Model states
        └── figures/             # Generated visualizations
```

**Primitive Interface**:
```python
class Experiment:
    """First-class experiment object"""

    def __init__(self, path: Path):
        self.path = path
        self.name = path.name
        self.readme = self._load_readme()
        self.notes = self._load_notes()
        self.lineage = self._load_lineage()
        self.latest_run = self._find_latest_run()

    @property
    def status(self) -> Literal['planning', 'running', 'completed', 'failed']:
        """Determine experiment status from run state"""

    def get_parent(self) -> Optional['Experiment']:
        """Navigate to parent experiment via lineage"""

    def get_children(self) -> List['Experiment']:
        """Find all child experiments"""

    def create_child(self, name: str, config: dict) -> 'Experiment':
        """Spawn new experiment with this as parent"""
```

### 2. Dataset

**What it is**: Abstract representation of training data with metadata and provenance.

**Structure**:
```python
@dataclass
class Dataset:
    """Dataset primitive - source-agnostic"""
    name: str
    source_type: Literal['local', 'huggingface', 'kaggle', 'url']
    source_uri: str  # Path, HF dataset ID, Kaggle slug, or URL
    samples: int
    splits: Dict[str, int]  # {'train': 50000, 'val': 5000}
    preprocessing: Optional[str]  # Reference to preprocessing script
    metadata: Dict[str, Any]  # Arbitrary metadata

    def load(self) -> Iterator[Dict]:
        """Load dataset regardless of source"""

    def prepare(self, output_dir: Path) -> Path:
        """Download/preprocess and cache locally"""
```

**Registry**:
```json
// training-datasets/registry.json
{
  "characters": {
    "source_type": "local",
    "source_uri": "training-datasets/characters.jsonl",
    "samples": 10000,
    "splits": {"train": 10000}
  },
  "gsm8k": {
    "source_type": "huggingface",
    "source_uri": "openai/gsm8k",
    "samples": 7473,
    "splits": {"train": 7473, "test": 1319}
  }
}
```

### 3. Pedagogy

**What it is**: Pluggable strategy for how data is presented during training.

**Interface**:
```python
class PedagogyStrategy(ABC):
    """Abstract pedagogy - defines HOW to teach"""

    @abstractmethod
    def get_batch(self, datasets: List[Dataset], iteration: int) -> Tuple[Tensor, Dict]:
        """Generate training batch with metadata"""

    @abstractmethod
    def get_config(self) -> Dict:
        """Serialize configuration for reproducibility"""

class HierarchicalCompositor(PedagogyStrategy):
    """Present ALL layers every iteration (L0→L1→L2→L3+)"""

    def __init__(self, layers: List[DatasetLayer]):
        self.layers = layers

    def get_batch(self, datasets, iteration):
        # Compose from all layers
        batch = []
        for layer in self.layers:
            batch.append(layer.sample())
        return torch.cat(batch), {'strategy': 'hierarchical'}

class CurriculumCycling(PedagogyStrategy):
    """Cycle through curriculum levels"""

    def __init__(self, levels: List[CurriculumLevel]):
        self.levels = levels
        self.current_level = 0
```

**Registry**:
```python
PEDAGOGY_REGISTRY = {
    'hierarchical_compositor': HierarchicalCompositor,
    'curriculum_cycling': CurriculumCycling,
    'progressive_difficulty': ProgressiveDifficulty,
}
```

### 4. Checkpoint

**What it is**: Model state snapshot with complete metadata for reproducibility.

**Structure**:
```python
@dataclass
class Checkpoint:
    """Model checkpoint primitive"""
    path: Path
    iteration: int
    loss: float
    timestamp: float
    model_state: Dict  # state_dict
    optimizer_state: Dict
    config: Dict  # Full training config
    metrics: Dict  # Current metrics at save time

    def load(self) -> Tuple[nn.Module, Dict]:
        """Load model and metadata"""

    def spawn_experiment(self, name: str) -> 'Experiment':
        """Create new experiment from this checkpoint"""

    @property
    def experiment(self) -> 'Experiment':
        """Get parent experiment"""
```

### 5. Run

**What it is**: Single training execution with full observability.

**Structure**:
```python
class Run:
    """Single training run - one per experiment"""

    def __init__(self, experiment: Experiment, config: Dict):
        self.experiment = experiment
        self.config = config
        self.output_dir = experiment.path / 'runs' / self._generate_timestamp()
        self.metrics_stream = MetricsStream(self.output_dir / 'metrics.jsonl')

    @property
    def status(self) -> Literal['starting', 'running', 'completed', 'failed']:
        """Infer status from metrics stream"""

    def log_metrics(self, metrics: Dict):
        """Append to metrics.jsonl"""
        self.metrics_stream.append(metrics)

    def save_checkpoint(self, model: nn.Module, iteration: int) -> Checkpoint:
        """Save model checkpoint with full metadata"""

    def get_latest_checkpoint(self) -> Optional[Checkpoint]:
        """Get most recent checkpoint"""
```

### 6. Lineage

**What it is**: Experiment genealogy tracking provenance and relationships.

**Structure**:
```python
@dataclass
class Lineage:
    """Experiment genealogy"""
    experiment_name: str
    parent_checkpoint: Optional[Path]  # Where did this model come from?
    datasets: List[Dict]  # What data was used?
    architectural_changes: List[str]  # What changed from parent?
    children: List[str]  # What experiments spawned from this?

    def add_child(self, child_name: str):
        """Register new child experiment"""

    def get_ancestry(self) -> List['Experiment']:
        """Get full lineage back to root"""

    def visualize(self) -> Graph:
        """Generate genealogy tree"""
```

**File Format** (`lineage.json`):
```json
{
  "experiment_name": "phase3_text_only_control",
  "parent_checkpoint": "experiments/phase1_unified_convergence/runs/convergence_20251102_193943/checkpoints/checkpoint_final.pt",
  "datasets": [
    {"name": "characters", "samples": 10000, "source": "training-datasets/characters.jsonl"},
    {"name": "syllables", "samples": 2100, "source": "training-datasets/syllables.jsonl"}
  ],
  "architectural_changes": [
    "Layer 0 brainstem constraint (256 neurons)",
    "Hierarchical compositor pedagogy"
  ],
  "children": []
}
```

---

## Compositional Features (Built from Primitives)

Once primitives are defined, features compose naturally:

### Feature: Dashboard (Immediate)
```python
# Built from: Experiment + Run + MetricsStream
dashboard = Dashboard(
    experiments=discover_experiments(),  # Returns List[Experiment]
    refresh_interval=5
)
```

### Feature: Dataset Import (Future)
```python
# Built from: Dataset primitive
dataset = Dataset.from_huggingface("openai/gsm8k")
dataset.prepare(output_dir=Path("training-datasets"))
```

### Feature: Experiment Creation (Future)
```python
# Built from: Experiment + Lineage + Checkpoint
parent = Experiment.load("phase3_text_only_control")
child = parent.create_child(
    name="phase4_multilingual",
    checkpoint=parent.latest_run.get_latest_checkpoint(),
    datasets=[Dataset.load("arabic_primitives")],
    architectural_changes=["Add Arabic primitive layer"]
)
```

### Feature: Push-Button Training (Future)
```python
# Built from: Experiment + Pedagogy + Dataset + Run
experiment = Experiment.create_new(
    name="my_experiment",
    pedagogy=PEDAGOGY_REGISTRY['hierarchical_compositor'](),
    datasets=[Dataset.load("characters"), Dataset.load("syllables")],
    model_config={'n_layer': 16, 'n_embd': 1024}
)

run = experiment.launch_training(gpu=0, port=8050)
```

---

## Implementation Plan

### Phase 1: Define Primitives (Now)
- [ ] Create `src/primitives/` module
- [ ] Implement: `Experiment`, `Dataset`, `Checkpoint`, `Run`, `Lineage`
- [ ] Write tests for each primitive
- [ ] Document interfaces

### Phase 2: Refactor Existing (Soon)
- [ ] Migrate existing experiments to primitive structure
- [ ] Create `lineage.json` for existing experiments
- [ ] Update training scripts to use primitives

### Phase 3: Simple Dashboard (Next)
- [ ] Landing: Browse experiments (uses `Experiment` primitive)
- [ ] Experiment view: README + Live monitor (uses `Run` primitive)
- [ ] Genealogy: Tree view + Create child (uses `Lineage` primitive)

### Phase 4: Advanced Features (Future)
- [ ] Dataset import UI (uses `Dataset` primitive)
- [ ] Pedagogy selection (uses `PedagogyStrategy` primitive)
- [ ] Push-button training (composes all primitives)

---

## Why This Matters

**Without correct primitives**:
- ❌ Each feature requires custom plumbing
- ❌ Code duplication across scripts
- ❌ Refactors break everything
- ❌ Can't add features without rewriting

**With correct primitives**:
- ✅ Features compose naturally
- ✅ Single source of truth
- ✅ Refactors only touch primitives
- ✅ New features = combining existing primitives

**Example**:
- Want genealogy tree? Already have `Lineage` primitive.
- Want to spawn experiment? Already have `Experiment.create_child()`.
- Want dataset import? Already have `Dataset.from_huggingface()`.

The primitives ARE the architecture. Everything else is just composition.

---

## Design Philosophy

**From Layer 0 Brainstem Architecture**:

> "Just as all information must flow through 256 center neurons at Layer 0, all features must flow through these 6 core primitives. There is no bypass. Define them correctly once, build everything else compositionally."

**From Hierarchical Pedagogy**:

> "Just as we teach L0 primitives before L1 composition, we must define software primitives before feature composition. The order matters. Skip the foundation, and the structure collapses."

This is not YAGNI. This is architectural foresight.
