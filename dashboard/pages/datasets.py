"""
Datasets Page - Manage source datasets and create training datasets

Tabs:
1. Source Datasets - Download raw datasets from various sources
2. Create Training Dataset - Mix sources, choose tokenization, create dataset
3. Training Datasets - Registry of created training datasets for experiments
"""

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import dash
from dash import html, dcc, callback, Input, Output, State, ALL
import dash_bootstrap_components as dbc

dash.register_page(__name__, path='/datasets', name='Datasets', order=3)

# Project root
PROJECT_ROOT = Path(__file__).parent.parent.parent
TRAINING_DATASETS_DIR = PROJECT_ROOT / "training-datasets"
REGISTRY_FILE = TRAINING_DATASETS_DIR / "training_registry.json"

# ============================================================================
# Source Dataset Catalog
# ============================================================================

SOURCE_DATASETS = {
    # ============================================================================
    # Text / Language
    # ============================================================================
    'shakespeare': {
        'name': 'Tiny Shakespeare',
        'description': 'Complete works of Shakespeare (~1.1MB). Classic character-level language modeling dataset.',
        'category': 'text',
        'size_estimate': '1.1 MB',
        'samples': '~1.1M characters',
        'script': 'infrastructure/data_prep/prepare_shakespeare.py',
        'check_file': 'training-datasets/shakespeare/input.txt',
        'data_file': 'training-datasets/shakespeare/input.txt',
    },
    'tinystories': {
        'name': 'TinyStories',
        'description': 'Synthetic short stories by GPT-3.5/4. Excellent for training small language models.',
        'category': 'text',
        'size_estimate': '400 MB',
        'samples': '~2.1M stories',
        'script': 'infrastructure/data_prep/prepare_tinystories.py',
        'check_file': 'training-datasets/tinystories/train.txt',
        'data_file': 'training-datasets/tinystories/train.txt',
    },
    'wikitext103': {
        'name': 'WikiText-103',
        'description': 'High-quality Wikipedia articles. Standard language modeling benchmark.',
        'category': 'text',
        'size_estimate': '500 MB',
        'samples': '~100M tokens',
        'script': 'infrastructure/data_prep/prepare_wikitext103.py',
        'check_file': 'training-datasets/wikitext-103/train.txt',
        'data_file': 'training-datasets/wikitext-103/train.txt',
    },
    'openwebtext': {
        'name': 'OpenWebText',
        'description': 'Open recreation of GPT-2 WebText. Web pages from Reddit links. Use --subset for smaller download.',
        'category': 'text',
        'size_estimate': '38 GB (full)',
        'samples': '~8M documents',
        'script': 'infrastructure/data_prep/prepare_openwebtext.py',
        'check_file': 'training-datasets/openwebtext/train.txt',
        'data_file': 'training-datasets/openwebtext/train.txt',
    },

    # ============================================================================
    # Code
    # ============================================================================
    'codeparrot': {
        'name': 'CodeParrot Python',
        'description': 'Clean Python code from GitHub. Good for code understanding.',
        'category': 'code',
        'size_estimate': '~500 MB (100K files)',
        'samples': '100,000 Python files',
        'script': 'infrastructure/data_prep/prepare_codeparrot.py',
        'check_file': 'training-datasets/codeparrot/train.txt',
        'data_file': 'training-datasets/codeparrot/train.txt',
    },
    'thestack': {
        'name': 'The Stack (Python)',
        'description': 'BigCode multilingual code dataset. Requires HuggingFace auth.',
        'category': 'code',
        'size_estimate': '~500 MB (50K files)',
        'samples': '50,000 Python files',
        'script': 'infrastructure/data_prep/prepare_thestack.py',
        'check_file': 'training-datasets/the-stack/python.txt',
        'data_file': 'training-datasets/the-stack/python.txt',
    },

    # ============================================================================
    # Math / Reasoning
    # ============================================================================
    'gsm8k': {
        'name': 'GSM8K',
        'description': 'Grade School Math 8K - 8,500 math word problems with chain-of-thought solutions.',
        'category': 'math',
        'size_estimate': '5 MB',
        'samples': '8,500 problems',
        'script': 'infrastructure/data_prep/prepare_gsm8k_dataset.py',
        'check_file': 'training-datasets/gsm8k/train.txt',
        'data_file': 'training-datasets/gsm8k/train.txt',
    },
    'math_competition': {
        'name': 'MATH Competition',
        'description': 'Competition mathematics - 12,500 challenging problems across 7 subjects.',
        'category': 'math',
        'size_estimate': '20 MB',
        'samples': '12,500 problems',
        'script': 'infrastructure/data_prep/prepare_math.py',
        'check_file': 'training-datasets/math/train.txt',
        'data_file': 'training-datasets/math/train.txt',
    },
    'arithmetic_simple': {
        'name': 'Simple Arithmetic',
        'description': '10,000 simple arithmetic expressions (a + b = c). Generated locally.',
        'category': 'math',
        'size_estimate': '0.2 MB',
        'samples': '10,000 expressions',
        'script': 'infrastructure/data_prep/generate_arithmetic_simple.py',
        'check_file': 'training-datasets/math-primitives/arithmetic/simple.txt',
        'data_file': 'training-datasets/math-primitives/arithmetic/simple.txt',
    },
    'math_undergrad': {
        'name': 'Undergraduate Math',
        'description': '10,000 undergraduate math problems (calculus, linear algebra, statistics).',
        'category': 'math',
        'size_estimate': '0.5 MB',
        'samples': '10,000 problems',
        'script': 'infrastructure/data_prep/generate_math_undergrad.py',
        'check_file': 'training-datasets/math-primitives/undergrad/problems.txt',
        'data_file': 'training-datasets/math-primitives/undergrad/problems.txt',
    },
    'hellaswag': {
        'name': 'HellaSwag',
        'description': 'Commonsense reasoning - sentence completion with plausible alternatives.',
        'category': 'reasoning',
        'size_estimate': '50 MB',
        'samples': '~40K examples',
        'script': 'infrastructure/data_prep/prepare_hellaswag.py',
        'check_file': 'training-datasets/hellaswag/train.txt',
        'data_file': 'training-datasets/hellaswag/train.txt',
    },

    # ============================================================================
    # Instruction / Dialogue
    # ============================================================================
    'alpaca': {
        'name': 'Alpaca',
        'description': '52K instruction-following examples. Good for instruction tuning.',
        'category': 'instruction',
        'size_estimate': '25 MB',
        'samples': '52,000 instructions',
        'script': 'infrastructure/data_prep/prepare_alpaca.py',
        'check_file': 'training-datasets/alpaca/train.txt',
        'data_file': 'training-datasets/alpaca/train.txt',
    },
    'oasst': {
        'name': 'Open Assistant (OASST)',
        'description': 'Human-generated assistant conversations. Multi-turn dialogues with quality ratings.',
        'category': 'instruction',
        'size_estimate': '100 MB',
        'samples': '~160K messages',
        'script': 'infrastructure/data_prep/prepare_oasst.py',
        'check_file': 'training-datasets/oasst/train.txt',
        'data_file': 'training-datasets/oasst/train.txt',
    },
}


# ============================================================================
# Helper Functions
# ============================================================================

def get_source_status(dataset_id: str) -> dict:
    """Check if source dataset is downloaded"""
    dataset = SOURCE_DATASETS.get(dataset_id, {})
    check_file = PROJECT_ROOT / dataset.get('check_file', '')

    if check_file.exists():
        size_bytes = check_file.stat().st_size
        return {
            'status': 'ready',
            'size_mb': size_bytes / (1024 * 1024),
            'path': str(check_file),
        }
    return {'status': 'not_downloaded', 'size_mb': 0, 'path': None}


def get_downloaded_sources() -> list:
    """Get list of downloaded source datasets"""
    downloaded = []
    for dataset_id, dataset in SOURCE_DATASETS.items():
        status = get_source_status(dataset_id)
        if status['status'] == 'ready':
            downloaded.append({
                'id': dataset_id,
                'name': dataset['name'],
                'size_mb': status['size_mb'],
                'path': status['path'],
            })
    return downloaded


def load_training_registry() -> list:
    """Load the training dataset registry"""
    if REGISTRY_FILE.exists():
        try:
            with open(REGISTRY_FILE, 'r') as f:
                return json.load(f)
        except:
            return []
    return []


def save_training_registry(registry: list):
    """Save the training dataset registry"""
    TRAINING_DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    with open(REGISTRY_FILE, 'w') as f:
        json.dump(registry, f, indent=2)


# ============================================================================
# Tab 1: Source Datasets
# ============================================================================

def create_source_card(dataset_id: str, dataset: dict) -> dbc.Card:
    """Create a card for a source dataset"""
    status = get_source_status(dataset_id)
    is_ready = status['status'] == 'ready'

    category_colors = {'text': 'primary', 'math': 'success', 'reasoning': 'warning'}
    badge_color = category_colors.get(dataset['category'], 'secondary')

    if is_ready:
        status_badge = dbc.Badge([
            html.I(className="bi bi-check-circle me-1"),
            f"Ready ({status['size_mb']:.1f} MB)"
        ], color="success", className="ms-2")
        action_btn = dbc.Button([
            html.I(className="bi bi-check me-1"), "Downloaded"
        ], color="outline-success", size="sm", disabled=True)
    else:
        status_badge = dbc.Badge([
            html.I(className="bi bi-cloud-download me-1"), "Not Downloaded"
        ], color="secondary", className="ms-2")
        action_btn = dbc.Button([
            html.I(className="bi bi-download me-2"), "Download"
        ], id={'type': 'download-btn', 'dataset': dataset_id}, color="primary", size="sm")

    return dbc.Card([
        dbc.CardBody([
            dbc.Row([
                dbc.Col([
                    html.H5([dataset['name'], status_badge], className="mb-1"),
                    dbc.Badge(dataset['category'].title(), color=badge_color, className="me-2"),
                    html.Small(f"~{dataset['size_estimate']} | {dataset['samples']}", className="text-muted"),
                ], width=9),
                dbc.Col([action_btn], width=3, className="text-end"),
            ]),
            html.P(dataset['description'], className="card-text mt-2 mb-0 text-muted small"),
        ])
    ], className="mb-2")


def create_source_datasets_tab():
    """Create the source datasets tab content"""
    cards = [create_source_card(did, d) for did, d in SOURCE_DATASETS.items()]

    return html.Div([
        dbc.Alert([
            html.I(className="bi bi-info-circle me-2"),
            "Download raw source datasets that will be used to create training datasets."
        ], color="info", className="mb-3"),

        # Download output area
        dbc.Collapse([
            dbc.Alert([
                html.H6(id="download-title", className="mb-2"),
                html.Pre(id="download-output", style={
                    'maxHeight': '200px', 'overflow': 'auto',
                    'backgroundColor': '#1e1e1e', 'color': '#d4d4d4',
                    'padding': '10px', 'borderRadius': '5px', 'fontSize': '11px',
                })
            ], id="download-alert", color="info")
        ], id="download-collapse", is_open=False),

        html.Div(id="source-cards-container", children=cards),
    ])


# ============================================================================
# Tab 2: Create Training Dataset
# ============================================================================

def create_training_dataset_tab():
    """Create the training dataset creation tab"""
    downloaded = get_downloaded_sources()

    if not downloaded:
        return dbc.Alert([
            html.I(className="bi bi-exclamation-triangle me-2"),
            "No source datasets downloaded yet. Go to the ",
            html.Strong("Source Datasets"),
            " tab to download some first."
        ], color="warning")

    source_options = [{'label': f"{d['name']} ({d['size_mb']:.1f} MB)", 'value': d['id']} for d in downloaded]

    return html.Div([
        dbc.Alert([
            html.I(className="bi bi-info-circle me-2"),
            "Create a training dataset by selecting sources and tokenization method."
        ], color="info", className="mb-3"),

        dbc.Row([
            # Left column - Configuration
            dbc.Col([
                dbc.Card([
                    dbc.CardHeader([html.I(className="bi bi-gear me-2"), "Configuration"]),
                    dbc.CardBody([
                        # Dataset name
                        dbc.Label("Dataset Name", className="fw-bold"),
                        dbc.Input(
                            id="training-dataset-name",
                            placeholder="e.g., shakespeare_byte_v1",
                            className="mb-3"
                        ),

                        # Source selection
                        dbc.Label("Source Datasets", className="fw-bold"),
                        dbc.Checklist(
                            id="source-selection",
                            options=source_options,
                            value=[downloaded[0]['id']] if downloaded else [],
                            className="mb-3"
                        ),

                        # Tokenization
                        dbc.Label("Tokenization", className="fw-bold"),
                        dbc.RadioItems(
                            id="tokenization-method",
                            options=[
                                {
                                    'label': html.Span([
                                        html.Strong("Byte-level (256 vocab)"),
                                        html.Br(),
                                        html.Small("Raw bytes, no tokenizer needed. Used by classic BDH.", className="text-muted")
                                    ]),
                                    'value': 'byte'
                                },
                                {
                                    'label': html.Span([
                                        html.Strong("BPE (32K vocab)"),
                                        html.Br(),
                                        html.Small("Subword tokenization. Better for larger models.", className="text-muted")
                                    ]),
                                    'value': 'bpe'
                                },
                            ],
                            value='byte',
                            className="mb-3"
                        ),

                        # Train/Val split
                        dbc.Label("Train/Val Split", className="fw-bold"),
                        dbc.Input(
                            id="train-val-split",
                            type="number",
                            value=90,
                            min=50, max=99, step=1,
                            className="mb-1"
                        ),
                        html.Small("Percentage for training (remainder for validation)", className="text-muted mb-3 d-block"),

                        # Create button
                        dbc.Button([
                            html.I(className="bi bi-plus-circle me-2"),
                            "Create Training Dataset"
                        ], id="create-dataset-btn", color="primary", className="w-100 mt-3"),
                    ])
                ])
            ], width=6),

            # Right column - Preview
            dbc.Col([
                dbc.Card([
                    dbc.CardHeader([html.I(className="bi bi-eye me-2"), "Preview"]),
                    dbc.CardBody(id="dataset-preview", children=[
                        html.P("Select sources to see preview...", className="text-muted")
                    ])
                ]),

                # Creation output
                dbc.Collapse([
                    dbc.Alert([
                        html.H6(id="create-title", className="mb-2"),
                        html.Pre(id="create-output", style={
                            'maxHeight': '200px', 'overflow': 'auto',
                            'backgroundColor': '#1e1e1e', 'color': '#d4d4d4',
                            'padding': '10px', 'borderRadius': '5px', 'fontSize': '11px',
                        })
                    ], id="create-alert", color="info", className="mt-3")
                ], id="create-collapse", is_open=False),
            ], width=6),
        ])
    ])


# ============================================================================
# Tab 3: Training Datasets Registry
# ============================================================================

def create_registry_tab():
    """Create the training datasets registry tab"""
    registry = load_training_registry()

    if not registry:
        return dbc.Alert([
            html.I(className="bi bi-inbox me-2"),
            "No training datasets created yet. Go to the ",
            html.Strong("Create Dataset"),
            " tab to create one."
        ], color="secondary")

    cards = []
    for dataset in registry:
        status_color = "success" if dataset.get('status') == 'ready' else "warning"
        cards.append(
            dbc.Card([
                dbc.CardBody([
                    dbc.Row([
                        dbc.Col([
                            html.H5([
                                dataset['name'],
                                dbc.Badge(dataset.get('status', 'unknown').title(),
                                         color=status_color, className="ms-2")
                            ], className="mb-1"),
                            html.Small([
                                f"Tokenization: {dataset.get('tokenization', 'unknown').upper()} | ",
                                f"Size: {dataset.get('size_mb', 0):.1f} MB | ",
                                f"Created: {dataset.get('created', 'unknown')[:10]}"
                            ], className="text-muted"),
                        ], width=9),
                        dbc.Col([
                            dbc.Badge(f"ID: {dataset.get('id', 'N/A')[:8]}", color="light", text_color="dark")
                        ], width=3, className="text-end"),
                    ]),
                    html.P([
                        html.Strong("Sources: "),
                        ", ".join(dataset.get('sources', []))
                    ], className="mb-0 mt-2 small"),
                    html.P([
                        html.Strong("Path: "),
                        html.Code(dataset.get('path', 'N/A'), className="small")
                    ], className="mb-0 small text-muted"),
                ])
            ], className="mb-2")
        )

    return html.Div([
        dbc.Alert([
            html.I(className="bi bi-info-circle me-2"),
            "Training datasets ready for use in experiments. Select these when creating training runs."
        ], color="info", className="mb-3"),

        dbc.Row([
            dbc.Col([
                html.H6(f"{len(registry)} Training Dataset(s)", className="mb-3")
            ]),
            dbc.Col([
                dbc.Button([
                    html.I(className="bi bi-arrow-clockwise me-2"), "Refresh"
                ], id="refresh-registry", color="outline-secondary", size="sm")
            ], className="text-end"),
        ]),

        html.Div(id="registry-cards", children=cards),
    ])


# ============================================================================
# Main Layout
# ============================================================================

layout = dbc.Container([
    # Header
    dbc.Row([
        dbc.Col([
            html.H1([html.I(className="bi bi-database me-3"), "Dataset Management"], className="mb-2"),
            html.P("Download source datasets, create training datasets, and manage the registry.",
                   className="text-muted"),
        ])
    ], className="mb-4"),

    # Tabs
    dbc.Tabs([
        dbc.Tab(
            label="Source Datasets",
            tab_id="tab-sources",
            children=html.Div(id="tab-sources-content"),
            tab_style={"marginLeft": "0"},
        ),
        dbc.Tab(
            label="Create Dataset",
            tab_id="tab-create",
            children=html.Div(id="tab-create-content"),
        ),
        dbc.Tab(
            label="Training Datasets",
            tab_id="tab-registry",
            children=html.Div(id="tab-registry-content"),
        ),
    ], id="dataset-tabs", active_tab="tab-sources", className="mb-4"),

], fluid=True, className="py-4")


# ============================================================================
# Callbacks
# ============================================================================

@callback(
    Output("tab-sources-content", "children"),
    Input("dataset-tabs", "active_tab"),
)
def render_sources_tab(active_tab):
    if active_tab == "tab-sources":
        return create_source_datasets_tab()
    return ""


@callback(
    Output("tab-create-content", "children"),
    Input("dataset-tabs", "active_tab"),
)
def render_create_tab(active_tab):
    if active_tab == "tab-create":
        return create_training_dataset_tab()
    return ""


@callback(
    Output("tab-registry-content", "children"),
    Input("dataset-tabs", "active_tab"),
)
def render_registry_tab(active_tab):
    if active_tab == "tab-registry":
        return create_registry_tab()
    return ""


@callback(
    Output("registry-cards", "children"),
    Input("refresh-registry", "n_clicks"),
    prevent_initial_call=True,
)
def refresh_registry(n_clicks):
    """Refresh the registry cards when button is clicked"""
    registry = load_training_registry()
    if not registry:
        return []

    cards = []
    for dataset in registry:
        status_color = "success" if dataset.get('status') == 'ready' else "warning"
        cards.append(
            dbc.Card([
                dbc.CardBody([
                    dbc.Row([
                        dbc.Col([
                            html.H5([
                                dataset['name'],
                                dbc.Badge(dataset.get('status', 'unknown').title(),
                                         color=status_color, className="ms-2")
                            ], className="mb-1"),
                            html.Small([
                                f"Tokenization: {dataset.get('tokenization', 'unknown').upper()} | ",
                                f"Size: {dataset.get('size_mb', 0):.1f} MB | ",
                                f"Created: {dataset.get('created', 'unknown')[:10]}"
                            ], className="text-muted"),
                        ], width=9),
                        dbc.Col([
                            dbc.Badge(f"ID: {dataset.get('id', 'N/A')[:8]}", color="light", text_color="dark")
                        ], width=3, className="text-end"),
                    ]),
                    html.P([
                        html.Strong("Sources: "),
                        ", ".join(dataset.get('sources', []))
                    ], className="mb-0 mt-2 small"),
                    html.P([
                        html.Strong("Path: "),
                        html.Code(dataset.get('path', 'N/A'), className="small")
                    ], className="mb-0 small text-muted"),
                ])
            ], className="mb-2")
        )
    return cards


@callback(
    Output("download-collapse", "is_open"),
    Output("download-output", "children"),
    Output("download-alert", "color"),
    Output("download-title", "children"),
    Output("source-cards-container", "children"),
    Input({'type': 'download-btn', 'dataset': ALL}, 'n_clicks'),
    State({'type': 'download-btn', 'dataset': ALL}, 'id'),
    prevent_initial_call=True,
)
def download_source_dataset(n_clicks_list, ids):
    """Handle source dataset download"""
    ctx = dash.callback_context
    if not ctx.triggered or not any(n_clicks_list):
        return dash.no_update, dash.no_update, dash.no_update, dash.no_update, dash.no_update

    triggered_id = ctx.triggered[0]['prop_id']
    if 'download-btn' not in triggered_id:
        return dash.no_update, dash.no_update, dash.no_update, dash.no_update, dash.no_update

    button_id = json.loads(triggered_id.rsplit('.', 1)[0])
    dataset_id = button_id['dataset']
    dataset = SOURCE_DATASETS.get(dataset_id)

    if not dataset:
        return True, "Dataset not found", "danger", "Error", dash.no_update

    script_path = PROJECT_ROOT / dataset['script']
    try:
        result = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=str(PROJECT_ROOT),
            capture_output=True, text=True, timeout=300,
        )
        output = result.stdout
        if result.returncode != 0:
            output += f"\n\nErrors:\n{result.stderr}"
        alert_color = "success" if result.returncode == 0 else "warning"
        title = f"Downloaded: {dataset['name']}" if result.returncode == 0 else f"Warning: {dataset['name']}"
    except Exception as e:
        output = str(e)
        alert_color = "danger"
        title = "Download Error"

    # Rebuild cards
    cards = [create_source_card(did, d) for did, d in SOURCE_DATASETS.items()]
    return True, output, alert_color, title, cards


@callback(
    Output("dataset-preview", "children"),
    Input("source-selection", "value"),
    Input("tokenization-method", "value"),
    Input("train-val-split", "value"),
)
def update_preview(sources, tokenization, split):
    """Update the dataset preview"""
    if not sources:
        return html.P("Select at least one source dataset.", className="text-muted")

    # Calculate totals
    total_size = 0
    source_names = []
    for sid in sources:
        status = get_source_status(sid)
        if status['status'] == 'ready':
            total_size += status['size_mb']
            source_names.append(SOURCE_DATASETS[sid]['name'])

    vocab_size = 256 if tokenization == 'byte' else 32000
    train_pct = split or 90

    return html.Div([
        html.P([html.Strong("Sources: "), ", ".join(source_names)]),
        html.P([html.Strong("Total Size: "), f"{total_size:.1f} MB"]),
        html.P([html.Strong("Tokenization: "), f"{tokenization.upper()} ({vocab_size:,} vocab)"]),
        html.P([html.Strong("Split: "), f"{train_pct}% train / {100-train_pct}% val"]),
        html.Hr(),
        html.Small([
            html.I(className="bi bi-lightbulb me-1"),
            "Byte-level is recommended for BDH experiments under 100M parameters."
        ], className="text-muted")
    ])


@callback(
    Output("create-collapse", "is_open"),
    Output("create-output", "children"),
    Output("create-alert", "color"),
    Output("create-title", "children"),
    Input("create-dataset-btn", "n_clicks"),
    State("training-dataset-name", "value"),
    State("source-selection", "value"),
    State("tokenization-method", "value"),
    State("train-val-split", "value"),
    prevent_initial_call=True,
)
def create_training_dataset(n_clicks, name, sources, tokenization, split):
    """Create a new training dataset"""
    if not n_clicks:
        return dash.no_update, dash.no_update, dash.no_update, dash.no_update

    # Validation
    if not name or not name.strip():
        return True, "Please enter a dataset name.", "warning", "Validation Error"
    if not sources:
        return True, "Please select at least one source dataset.", "warning", "Validation Error"

    name = name.strip().replace(' ', '_')
    dataset_id = f"{name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    output_dir = TRAINING_DATASETS_DIR / "created" / dataset_id

    try:
        output_dir.mkdir(parents=True, exist_ok=True)

        # Combine source files
        combined_text = ""
        for source_id in sources:
            source = SOURCE_DATASETS.get(source_id)
            if source:
                source_file = PROJECT_ROOT / source['data_file']
                if source_file.exists():
                    with open(source_file, 'r', encoding='utf-8') as f:
                        combined_text += f.read() + "\n\n"

        if not combined_text:
            return True, "No source data found.", "danger", "Error"

        # Split train/val
        split_pct = (split or 90) / 100
        split_idx = int(len(combined_text) * split_pct)
        train_text = combined_text[:split_idx]
        val_text = combined_text[split_idx:]

        # Write files
        train_file = output_dir / "train.txt"
        val_file = output_dir / "val.txt"

        with open(train_file, 'w', encoding='utf-8') as f:
            f.write(train_text)
        with open(val_file, 'w', encoding='utf-8') as f:
            f.write(val_text)

        # Save config
        config = {
            'id': dataset_id,
            'name': name,
            'sources': sources,
            'tokenization': tokenization,
            'vocab_size': 256 if tokenization == 'byte' else 32000,
            'train_split': split or 90,
            'created': datetime.now().isoformat(),
        }
        with open(output_dir / "config.json", 'w') as f:
            json.dump(config, f, indent=2)

        # Calculate sizes
        train_size = train_file.stat().st_size / (1024 * 1024)
        val_size = val_file.stat().st_size / (1024 * 1024)
        total_size = train_size + val_size

        # Add to registry
        registry = load_training_registry()
        registry.append({
            'id': dataset_id,
            'name': name,
            'sources': sources,
            'tokenization': tokenization,
            'vocab_size': config['vocab_size'],
            'size_mb': total_size,
            'train_size_mb': train_size,
            'val_size_mb': val_size,
            'path': str(output_dir),
            'status': 'ready',
            'created': config['created'],
        })
        save_training_registry(registry)

        output = f"""Training Dataset Created Successfully!

ID: {dataset_id}
Name: {name}
Sources: {', '.join(sources)}
Tokenization: {tokenization.upper()} ({config['vocab_size']:,} vocab)

Files:
  - train.txt: {train_size:.2f} MB ({len(train_text):,} chars)
  - val.txt: {val_size:.2f} MB ({len(val_text):,} chars)

Path: {output_dir}

This dataset is now available in the Training Datasets registry."""

        return True, output, "success", f"Created: {name}"

    except Exception as e:
        return True, f"Error creating dataset: {e}", "danger", "Creation Error"
