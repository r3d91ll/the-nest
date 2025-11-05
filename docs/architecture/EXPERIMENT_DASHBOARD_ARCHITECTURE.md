# BDH Experiment Management Dashboard - Architecture

**Created**: 2025-11-03
**Status**: Planning / Design Document
**Purpose**: Unified GUI for experiment lifecycle management

---

## Vision

A single web application that serves as the **central interface for the entire BDH training pipeline**, providing:

- **Experiment Discovery**: Browse all experiments with status, metrics, and documentation
- **Live Monitoring**: Real-time training visualization when running, historical metrics when stopped
- **Model Management**: Track trained models, datasets used, and experiment lineage
- **Experiment Creation**: Wizard to create new experiments from datasets + pedagogies
- **Documentation Integration**: Render experiment READMEs directly in the dashboard

**Key Principle**: The dashboard IS the build pipeline interface - no need to use terminal except for initial launch.

---

## Application Structure

### Single-Port Application
- **Port**: 8050 (configurable)
- **Framework**: Dash (Plotly)
- **Launch**: `python -m src.utils.dashboard.app`

### Navigation Flow

```
┌─────────────────────────────────────────────────────────────┐
│  BDH Experiment Dashboard                        [Settings]  │
├─────────────────────────────────────────────────────────────┤
│  Home  │  Experiments  │  Datasets  │  Pedagogies  │  Models │
└─────────────────────────────────────────────────────────────┘

Landing Page (Home):
  ↓
  ┌──────────────────────────────────────────┐
  │  Experiment Gallery                       │
  │  ┌────────┐  ┌────────┐  ┌────────┐     │
  │  │ Phase  │  │ Phase  │  │ Phase  │     │
  │  │   1    │  │   2    │  │   3    │     │
  │  │ [DONE] │  │[RUNNING]│ [RUNNING]│     │
  │  └────────┘  └────────┘  └────────┘     │
  │                                          │
  │  [+ Create New Experiment]               │
  └──────────────────────────────────────────┘

Click Experiment → Experiment Detail View:
  ↓
  ┌──────────────────────────────────────────┐
  │  Phase 2 Grokking Study                  │
  ├──────────────────────────────────────────┤
  │  Documentation  │  Live Monitor  │  Model Card │
  └──────────────────────────────────────────┘
```

---

## Page Specifications

### 1. Home / Landing Page (Experiment Gallery)

**URL**: `/`

**Purpose**: Overview of all experiments with quick status

**Layout**:
```
┌─────────────────────────────────────────────────────────────┐
│  BDH Experiments                                             │
│  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━  │
│                                                              │
│  Active Experiments (2)                                      │
│  ┌──────────────────────┐  ┌──────────────────────┐        │
│  │ Phase 2 Grokking     │  │ Phase 3a Brainstem   │        │
│  │ ──────────────────── │  │ ──────────────────── │        │
│  │ Status: 🟢 RUNNING   │  │ Status: 🟢 RUNNING   │        │
│  │ Iteration: 12,450    │  │ Iteration: 5,260     │        │
│  │ Loss: 0.42           │  │ Loss: 0.54           │        │
│  │ GPU: 1 (18GB/24GB)   │  │ GPU: 2 (21GB/24GB)   │        │
│  │                      │  │                      │        │
│  │ [View Details →]     │  │ [View Details →]     │        │
│  └──────────────────────┘  └──────────────────────┘        │
│                                                              │
│  Completed Experiments (1)                                   │
│  ┌──────────────────────┐                                   │
│  │ Phase 1 Convergence  │                                   │
│  │ ──────────────────── │                                   │
│  │ Status: ✓ COMPLETED  │                                   │
│  │ Final Loss: 0.38     │                                   │
│  │ Trained: Nov 2       │                                   │
│  │ Model: ✓ Available   │                                   │
│  │                      │                                   │
│  │ [View Results →]     │                                   │
│  └──────────────────────┘                                   │
│                                                              │
│  ┌──────────────────────────────────────────────┐           │
│  │  [+ Create New Experiment]                   │           │
│  └──────────────────────────────────────────────┘           │
└─────────────────────────────────────────────────────────────┘
```

**Data Source**:
- Scan `experiments/*/runs/*/metrics.jsonl` for active runs
- Check for running processes via PID tracking or GPU monitoring
- Read `experiments/*/README.md` for descriptions

**Card Information**:
- Experiment name
- Status badge (🟢 Running / 🟡 Paused / ✓ Complete / ❌ Failed)
- Current/final metrics
- Resource usage (if running)
- Quick action button

---

### 2. Experiment Detail View

**URL**: `/experiment/<experiment_name>`

**Purpose**: Central hub for a specific experiment

**Tabs**:

#### Tab 1: Documentation

**URL**: `/experiment/<experiment_name>/docs`

**Content**:
- Render experiment's `README.md` as formatted markdown
- Include experiment metadata:
  - Created date
  - Hypothesis
  - Expected outcomes
  - Related experiments (lineage)
- Link to experiment directory in file browser

**Example**:
```markdown
# Phase 2 Grokking Study

**Hypothesis**: Extended primitive drilling induces grokking at L0-3

**Created**: 2025-11-02
**Parent Experiment**: Phase 1 Unified Convergence
**Status**: Running (GPU 1)

## Research Question
Does curriculum cycling (90% primitives / 10% reasoning) cause:
1. Generalization gap collapse
2. Plateau → sudden drop pattern
3. Sustained improvement

## Methodology
...
```

#### Tab 2: Live Monitor

**URL**: `/experiment/<experiment_name>/monitor`

**Content**:

**If Training is Running**:
- Real-time loss curves (auto-refresh every 5s)
- Training metrics dashboard
- System metrics (GPU, CPU, memory)
- Experiment-specific visualizations
  - Phase 2: Grokking criteria (5 indicators)
  - Phase 3: Layer activation visualization
- Current iteration / time elapsed
- "Stop Training" button (sends SIGTERM to process)

**If Training is Stopped**:
- Last available metrics from final checkpoint
- Final loss values
- Training duration
- Checkpoints available
- "Resume Training" button (if checkpoints exist)
- "View Training Log" button

**Layout** (Running):
```
┌─────────────────────────────────────────────────────────────┐
│  Phase 2 Grokking Study - Live Monitor                      │
│  Status: 🟢 RUNNING    Iteration: 12,450    Elapsed: 18h 23m│
├─────────────────────────────────────────────────────────────┤
│  ┌─────────────────────────────┬─────────────────────────┐  │
│  │  Loss Curves                 │  System Metrics         │  │
│  │  [Interactive Plotly Graph]  │  GPU: 18.2 / 24 GB      │  │
│  │                              │  CPU: 45%               │  │
│  │  Train: 0.41                 │  Temp: 72°C             │  │
│  │  Val: 0.42                   │                         │  │
│  └─────────────────────────────┴─────────────────────────┘  │
│                                                              │
│  ┌─────────────────────────────────────────────────────┐    │
│  │  Grokking Metrics: 3/5 ✓ GROKKING DETECTED!        │    │
│  │  [Progress bar: 60%]                                │    │
│  └─────────────────────────────────────────────────────┘    │
│                                                              │
│  [Stop Training]  [Download Logs]  [Checkpoints (23)]       │
└─────────────────────────────────────────────────────────────┘
```

#### Tab 3: Model Card

**URL**: `/experiment/<experiment_name>/model`

**Content**:

**If Model Trained**:
- Model architecture summary
- Final performance metrics
- Training configuration
- **Datasets Used** (linked, clickable):
  - L0 primitives: `gutenberg_chars` (12GB)
  - L1 syllables: `librivox_audio_segments` (45GB)
  - L3 reasoning: `arc_puzzles` (850MB)
- **Lineage**:
  - Parent experiment (if fine-tuned from existing model)
  - Child experiments (models trained using this as base)
- **Checkpoints**:
  - List of saved checkpoints with metrics
  - Download links
- **Use This Model**:
  - [Create New Experiment from This Model] button
  - Pre-fills wizard with this model as base

**If No Model Yet**:
- "Training in progress..." or "Experiment incomplete"
- Planned architecture details (from README)

**Example**:
```
┌─────────────────────────────────────────────────────────────┐
│  Model Card - Phase 2 Grokking Study                        │
├─────────────────────────────────────────────────────────────┤
│  Architecture: BDH-403M                                      │
│  ├─ Layers: 16                                               │
│  ├─ Embedding: 1024D                                         │
│  ├─ Heads: 16                                                │
│  └─ Parameters: 403.2M                                       │
│                                                              │
│  Performance:                                                │
│  ├─ Final Train Loss: 0.38                                   │
│  ├─ Final Val Loss: 0.40                                     │
│  └─ Generalization Gap: 0.02 ✓                              │
│                                                              │
│  Datasets Used:                                              │
│  ├─ [gutenberg_chars] 12GB - L0 primitives                  │
│  ├─ [arc_puzzles] 850MB - L3 reasoning                      │
│  └─ [os_commands] 120MB - L2 vocabulary                     │
│                                                              │
│  Lineage:                                                    │
│  ├─ Parent: Phase 1 Unified Convergence                     │
│  └─ Children: Phase 3a Brainstem (fine-tuned)               │
│                                                              │
│  Checkpoints (11):                                           │
│  ├─ convergence90_iter_5260.pt (4.6GB) [Download]           │
│  ├─ checkpoint_iter_5000.pt (4.6GB)                         │
│  └─ ...                                                      │
│                                                              │
│  [📋 Use This Model as Base for New Experiment]             │
└─────────────────────────────────────────────────────────────┘
```

---

### 3. Experiment Creation Wizard

**URL**: `/create-experiment`

**Purpose**: Guided workflow to create new experiment from primitives

**Steps**:

#### Step 1: Experiment Type

```
┌─────────────────────────────────────────────────────────────┐
│  Create New Experiment - Step 1: Type                        │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  What type of experiment?                                    │
│                                                              │
│  ○ Train from Scratch                                        │
│     Start with random initialization                         │
│                                                              │
│  ○ Fine-tune Existing Model                                  │
│     Continue training from checkpoint                        │
│     [Select Model: ▼ Phase 1 Unified Convergence]           │
│                                                              │
│  ○ Clone Experiment                                          │
│     Copy configuration from existing experiment              │
│     [Select Experiment: ▼ Phase 2 Grokking Study]           │
│                                                              │
│  [Next →]                                                    │
└─────────────────────────────────────────────────────────────┘
```

#### Step 2: Basic Info

```
┌─────────────────────────────────────────────────────────────┐
│  Create New Experiment - Step 2: Basic Info                 │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  Experiment Name:                                            │
│  [phase4_memory_retrieval_____________]                     │
│                                                              │
│  Hypothesis (one sentence):                                  │
│  [L3 episodic memory improves reasoning transfer________]   │
│                                                              │
│  Expected Outcome:                                           │
│  [○ Convergence  ○ Grokking  ○ Other: ____________]         │
│                                                              │
│  Parent Experiment (lineage):                                │
│  [▼ Phase 3a Brainstem Constraint]                          │
│                                                              │
│  [← Back]  [Next →]                                          │
└─────────────────────────────────────────────────────────────┘
```

#### Step 3: Datasets

```
┌─────────────────────────────────────────────────────────────┐
│  Create New Experiment - Step 3: Datasets                   │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  Select datasets for each layer:                             │
│                                                              │
│  L0 Primitives:                                              │
│  ☑ gutenberg_chars (12GB)                                    │
│  ☐ enwik8_bytes (100MB)                                      │
│                                                              │
│  L1 Segments:                                                │
│  ☑ librivox_audio_segments (45GB)                           │
│  ☐ phoneme_corpus (2.1GB)                                    │
│                                                              │
│  L2 Vocabulary:                                              │
│  ☑ os_commands (120MB)                                       │
│  ☑ common_crawl_words (5.5GB)                               │
│                                                              │
│  L3+ Reasoning:                                              │
│  ☑ arc_puzzles (850MB)                                       │
│  ☐ gsm8k_math (45MB)                                         │
│                                                              │
│  [+ Add Custom Dataset]                                      │
│                                                              │
│  [← Back]  [Next →]                                          │
└─────────────────────────────────────────────────────────────┘
```

#### Step 4: Pedagogy

```
┌─────────────────────────────────────────────────────────────┐
│  Create New Experiment - Step 4: Pedagogy                   │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  Training Strategy:                                          │
│                                                              │
│  ○ Hierarchical Composition (L0→L6 every iteration)          │
│     Standard layered training                                │
│                                                              │
│  ● Primitive Drilling (90% L0-3, 10% L4+)                   │
│     Grokking-focused curriculum                              │
│     └─ Primitive ratio: [90]%                               │
│     └─ Drilling window: [10000] iterations                  │
│                                                              │
│  ○ Curriculum Cycling (Phase 2 pattern)                      │
│     Plateau → drop detection with curriculum shifts          │
│                                                              │
│  ○ Custom                                                    │
│     [Define custom pedagogy...]                              │
│                                                              │
│  [← Back]  [Next →]                                          │
└─────────────────────────────────────────────────────────────┘
```

#### Step 5: Hardware & Launch

```
┌─────────────────────────────────────────────────────────────┐
│  Create New Experiment - Step 5: Launch                     │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  Hardware Configuration:                                     │
│  GPU: [▼ GPU 0 (24GB) - Available]                          │
│  Batch Size: [16]                                            │
│  Learning Rate: [3e-4]                                       │
│                                                              │
│  Convergence Target:                                         │
│  Target: [90]% convergence                                   │
│  Max Iterations: [50000]                                     │
│                                                              │
│  Monitoring:                                                 │
│  ☑ Enable live dashboard                                     │
│  ☑ Save checkpoints every [500] iterations                   │
│  ☑ Email alerts on completion                                │
│                                                              │
│  ┌────────────────────────────────────────────┐             │
│  │ ✓ Experiment will be created:               │             │
│  │   experiments/phase4_memory_retrieval/      │             │
│  │                                              │             │
│  │ ✓ Training script generated                 │             │
│  │ ✓ README template created                   │             │
│  │ ✓ Dashboard ready                           │             │
│  └────────────────────────────────────────────┘             │
│                                                              │
│  [← Back]  [Create & Start Training]  [Create Only]         │
└─────────────────────────────────────────────────────────────┘
```

**What Happens on Submit**:
1. Creates experiment directory structure:
   ```
   experiments/phase4_memory_retrieval/
   ├── README.md                 # Auto-generated template
   ├── code/
   │   ├── train.py             # Generated from pedagogy template
   │   └── config.yaml          # Datasets + hyperparameters
   ├── data/
   │   ├── DATA_SOURCES.md      # Selected datasets
   │   └── [symlinks to datasets]
   └── runs/                    # Ready for first run
   ```

2. Generates README from template:
   ```markdown
   # Phase 4 Memory Retrieval

   **Hypothesis**: L3 episodic memory improves reasoning transfer

   **Parent**: Phase 3a Brainstem Constraint

   **Expected Outcome**: Convergence

   ## Datasets
   - L0: gutenberg_chars (12GB)
   - L1: librivox_audio_segments (45GB)
   ...

   ## Pedagogy
   Primitive Drilling (90% L0-3, 10% L4+)

   ## Status
   Created: 2025-11-03
   Training: Not started
   ```

3. If "Create & Start Training" clicked:
   - Launches training script
   - Opens live monitor in new tab
   - Adds experiment to active experiments list

4. If "Create Only" clicked:
   - Creates structure
   - Returns to experiment gallery
   - User can manually start training later

---

### 4. Datasets Page

**URL**: `/datasets`

**Purpose**: Browse available datasets, view details, manage storage

**Layout**:
```
┌─────────────────────────────────────────────────────────────┐
│  Available Datasets                                          │
├─────────────────────────────────────────────────────────────┤
│  Search: [___________]  Filter: [All Layers ▼]              │
│                                                              │
│  L0 Primitives (3 datasets, 12.1GB)                          │
│  ├─ gutenberg_chars                                          │
│  │  └─ 12GB │ Characters │ Used in: 3 experiments           │
│  │  └─ [View Details] [Download]                            │
│  ├─ enwik8_bytes                                             │
│  │  └─ 100MB │ Byte sequences │ Used in: 0 experiments      │
│  └─ ...                                                      │
│                                                              │
│  L3+ Reasoning (5 datasets, 2.8GB)                           │
│  ├─ arc_puzzles                                              │
│  │  └─ 850MB │ Visual reasoning │ Used in: 4 experiments    │
│  │  └─ [View Details] [Download]                            │
│  └─ ...                                                      │
│                                                              │
│  [+ Add New Dataset]                                         │
└─────────────────────────────────────────────────────────────┘
```

**Dataset Detail Modal**:
- Source (Hugging Face, Kaggle, local, URL)
- Size and format
- Layer level (L0, L1, L2, L3+)
- Experiments using this dataset (linked)
- Download status
- [Remove Dataset] button

---

### 5. Pedagogies Page

**URL**: `/pedagogies`

**Purpose**: Manage training strategies, create custom pedagogies

**Layout**:
```
┌─────────────────────────────────────────────────────────────┐
│  Training Pedagogies                                         │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  Built-in Pedagogies:                                        │
│                                                              │
│  ┌──────────────────────────────────────────┐               │
│  │ Hierarchical Composition                  │               │
│  │ Present all layers (L0→L6) every         │               │
│  │ iteration. Standard training.             │               │
│  │ Used in: Phase 1, Phase 3a                │               │
│  └──────────────────────────────────────────┘               │
│                                                              │
│  ┌──────────────────────────────────────────┐               │
│  │ Primitive Drilling                        │               │
│  │ 90% primitives (L0-3), 10% reasoning      │               │
│  │ Induces grokking at lower layers          │               │
│  │ Used in: Phase 2                          │               │
│  └──────────────────────────────────────────┘               │
│                                                              │
│  Custom Pedagogies:                                          │
│  (none)                                                      │
│                                                              │
│  [+ Create Custom Pedagogy]                                  │
└─────────────────────────────────────────────────────────────┘
```

---

### 6. Models Page

**URL**: `/models`

**Purpose**: Gallery of trained models, quick access to model cards

**Layout**:
```
┌─────────────────────────────────────────────────────────────┐
│  Trained Models                                              │
├─────────────────────────────────────────────────────────────┤
│  Sort by: [Latest ▼]  Filter: [All ▼]                       │
│                                                              │
│  ┌──────────────────────┐  ┌──────────────────────┐        │
│  │ Phase 3a Brainstem   │  │ Phase 2 Grokking     │        │
│  │ ──────────────────── │  │ ──────────────────── │        │
│  │ 403M params          │  │ 403M params          │        │
│  │ 16 layers, 1024D     │  │ 16 layers, 1024D     │        │
│  │ Loss: 0.54           │  │ Loss: 0.38           │        │
│  │ Trained: Nov 3       │  │ Trained: Nov 2       │        │
│  │                      │  │                      │        │
│  │ [View Card →]        │  │ [View Card →]        │        │
│  │ [Use as Base]        │  │ [Use as Base]        │        │
│  └──────────────────────┘  └──────────────────────┘        │
└─────────────────────────────────────────────────────────────┘
```

---

## Technical Implementation

### Directory Structure
```
BDH/
├── src/
│   └── utils/
│       └── dashboard/
│           ├── app.py                    # Main Dash application
│           ├── pages/
│           │   ├── home.py              # Experiment gallery
│           │   ├── experiment_detail.py # Experiment view
│           │   ├── create_wizard.py     # Experiment creation
│           │   ├── datasets.py          # Dataset management
│           │   ├── pedagogies.py        # Pedagogy management
│           │   └── models.py            # Model gallery
│           ├── components/
│           │   ├── experiment_card.py   # Experiment cards for gallery
│           │   ├── live_monitor.py      # Real-time training viz
│           │   ├── model_card.py        # Model card renderer
│           │   └── grokking_metrics.py  # Grokking visualizations
│           └── utils/
│               ├── experiment_scanner.py # Scan experiments dir
│               ├── metrics_loader.py     # Load metrics.jsonl
│               └── generator.py          # Generate experiment templates
└── experiments/
    ├── phase1_unified_convergence/
    ├── phase2_grokking_study/
    └── phase3_text_only_control/
```

### Launch Command
```bash
# Single command to launch unified dashboard
python -m src.utils.dashboard.app --port 8050

# Dashboard serves all pages from single application
# No need for experiment-specific dashboard instances
```

### State Management
- Use `dcc.Store` for client-side state
- Cache experiment list (refresh every 30s)
- Track active training processes via PID file or GPU monitoring

### Data Flow
```
Experiment Directory
  ↓
Scanner reads: README.md, metrics.jsonl, checkpoints/
  ↓
Dashboard State (in-memory cache)
  ↓
Render appropriate page based on URL
```

---

## User Workflow Examples

### Example 1: Monitor Running Experiment
1. Open dashboard: `http://localhost:8050`
2. See "Phase 3a" card with 🟢 RUNNING
3. Click "View Details"
4. Automatically opens "Live Monitor" tab
5. Watch real-time loss curves updating

### Example 2: Create New Experiment
1. Click "[+ Create New Experiment]" on home page
2. Wizard Step 1: Select "Fine-tune Existing Model"
3. Wizard Step 2: Name it "phase4_memory_retrieval"
4. Wizard Step 3: Select datasets (pre-checked from parent)
5. Wizard Step 4: Choose "Primitive Drilling" pedagogy
6. Wizard Step 5: Assign GPU 0, click "Create & Start Training"
7. Dashboard creates experiment directory + README
8. Training starts automatically
9. Live monitor opens in new tab

### Example 3: Use Model for New Experiment
1. Navigate to "Models" page
2. Click "Phase 2 Grokking" card
3. Click "Use as Base" button
4. Wizard pre-filled with Phase 2 configuration
5. Modify datasets/pedagogy as needed
6. Launch new experiment from checkpoint

---

## Migration Path

**Current State**: Multiple dashboards, scattered across experiments

**Phase 1: Centralize**
1. Create `src/utils/dashboard/app.py` as unified entry point
2. Move `live_monitor.py` to `components/live_monitor.py`
3. Create `pages/home.py` (experiment gallery)

**Phase 2: Experiment Integration**
1. Create `pages/experiment_detail.py`
2. Integrate documentation rendering (README.md)
3. Integrate live monitor as tab

**Phase 3: Model Cards**
1. Create model card page
2. Scan checkpoints, link datasets
3. Track experiment lineage

**Phase 4: Creation Wizard**
1. Build multi-step wizard UI
2. Implement experiment template generator
3. Test creating experiment from dashboard

**Phase 5: Dataset/Pedagogy Management**
1. Dataset registry and browser
2. Pedagogy templates
3. Custom pedagogy editor

---

## Benefits

1. **Single Entry Point**: One URL for all experiment management
2. **Discoverability**: Easy to see what experiments exist and their status
3. **Documentation Integration**: READMEs live in the dashboard, not just filesystem
4. **Lineage Tracking**: Visual graph of experiment relationships
5. **Reduced Context Switching**: No need to leave dashboard for most tasks
6. **Reproducibility**: Experiment creation wizard ensures consistent structure
7. **Onboarding**: New users can explore experiments via GUI instead of terminal

---

## Next Steps

1. **Review this architecture** - ensure it matches your vision
2. **Create `app.py` skeleton** - multi-page Dash app with routing
3. **Build home page first** - experiment gallery with status
4. **Iteratively add pages** - documentation → live monitor → model card → wizard
5. **Deprecate scattered dashboards** - consolidate into single app

---

**Status**: ✅ Ready for implementation
