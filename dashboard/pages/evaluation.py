"""
Evaluation Page - Checkpoint Tester

Quick inference testing for checkpoints during training.
NOT a full chat application - just a simple checkpoint tester.

Uses the inference GPU configured in config.yaml to avoid conflicts with training.
"""

import dash
from dash import html, dcc, callback, Input, Output, State
import dash_bootstrap_components as dbc
from pathlib import Path
import json
import time
import torch
import sys

dash.register_page(__name__, path='/evaluation', name='Evaluation', order=2)

# Find BDH root directory
BDH_ROOT = Path(__file__).parent.parent.parent  # dashboard/pages -> dashboard -> BDH root
EXPERIMENTS_DIR = BDH_ROOT / "experiments"

# Add BDH to path for imports
if str(BDH_ROOT) not in sys.path:
    sys.path.insert(0, str(BDH_ROOT))

# Import config loader
from dashboard.config_loader import get_dashboard_config

# Global model cache (to avoid reloading on every generation)
_model_cache = {
    'model': None,
    'checkpoint_path': None,
    'config': None,
    'device': None,
    'tokenizer': None,  # BPE tokenizer or None for byte-level
    'vocab_size': 256
}


def get_experiments():
    """Get list of experiments with checkpoints"""
    experiments = []

    if not EXPERIMENTS_DIR.exists():
        return experiments

    for exp_dir in sorted(EXPERIMENTS_DIR.iterdir()):
        if not exp_dir.is_dir():
            continue
        if exp_dir.name.startswith('.') or exp_dir.name.startswith('_'):
            continue

        runs_dir = exp_dir / "runs"
        if not runs_dir.exists():
            continue

        # Check if any run has checkpoints
        has_checkpoints = False
        for run_dir in runs_dir.iterdir():
            if run_dir.is_dir():
                checkpoint_dir = run_dir / "checkpoints"
                if checkpoint_dir.exists() and any(checkpoint_dir.glob("*.pt")):
                    has_checkpoints = True
                    break

        if has_checkpoints:
            experiments.append(exp_dir.name)

    return experiments


def get_runs(experiment_name):
    """Get list of runs for an experiment"""
    runs = []

    if not experiment_name:
        return runs

    runs_dir = EXPERIMENTS_DIR / experiment_name / "runs"
    if not runs_dir.exists():
        return runs

    for run_dir in sorted(runs_dir.iterdir(), reverse=True):  # Most recent first
        if run_dir.is_dir() and not run_dir.name.startswith('.'):
            checkpoint_dir = run_dir / "checkpoints"
            if checkpoint_dir.exists() and any(checkpoint_dir.glob("*.pt")):
                runs.append(run_dir.name)

    return runs


def get_checkpoints(experiment_name, run_name):
    """Get list of checkpoints for a run"""
    checkpoints = []

    if not experiment_name or not run_name:
        return checkpoints

    checkpoint_dir = EXPERIMENTS_DIR / experiment_name / "runs" / run_name / "checkpoints"
    if not checkpoint_dir.exists():
        return checkpoints

    # Get all .pt files
    for cp_file in sorted(checkpoint_dir.glob("*.pt"), reverse=True):
        checkpoints.append(cp_file.name)

    # Add "latest" option at the top if we have checkpoints
    if checkpoints:
        checkpoints.insert(0, "latest")

    return checkpoints


def load_model(experiment_name, run_name, checkpoint_name, tokenizer_override=None):
    """Load a checkpoint into memory"""
    global _model_cache

    if not all([experiment_name, run_name, checkpoint_name]):
        return None, "Please select experiment, run, and checkpoint"

    checkpoint_dir = EXPERIMENTS_DIR / experiment_name / "runs" / run_name / "checkpoints"

    # Handle "latest" option
    if checkpoint_name == "latest":
        checkpoints = sorted(checkpoint_dir.glob("*.pt"))
        if not checkpoints:
            return None, "No checkpoints found"
        checkpoint_path = checkpoints[-1]
    else:
        checkpoint_path = checkpoint_dir / checkpoint_name

    if not checkpoint_path.exists():
        return None, f"Checkpoint not found: {checkpoint_path}"

    # Check if already loaded
    if _model_cache['checkpoint_path'] == str(checkpoint_path) and _model_cache['model'] is not None:
        return _model_cache, "Model already loaded (cached)"

    try:
        # Import BDH model
        from models.bdh import BDH, BDHConfig

        # Get inference GPU from config
        config = get_dashboard_config()
        inference_gpu = config.get_inference_gpu()

        if inference_gpu is not None:
            device = inference_gpu.device_id
        elif torch.cuda.is_available():
            # Fallback: use last GPU if no inference GPU configured
            # This is a reasonable default - use smallest/last GPU
            num_gpus = torch.cuda.device_count()
            device = f'cuda:{num_gpus - 1}' if num_gpus > 0 else 'cpu'
            print(f"Warning: No inference GPU configured. Using fallback: {device}")
        else:
            device = 'cpu'

        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

        # Get config from checkpoint or config.json
        config_file = EXPERIMENTS_DIR / experiment_name / "runs" / run_name / "config.json"
        if config_file.exists():
            with open(config_file) as f:
                run_config = json.load(f)
                model_config = run_config.get('model', {})
        else:
            # Try to infer from checkpoint
            model_config = checkpoint.get('config', {}).get('model', {})

        # Create model config
        bdh_config = BDHConfig(
            n_embd=model_config.get('n_embd', 256),
            n_layer=model_config.get('n_layer', 6),
            n_head=model_config.get('n_head', 4),
            vocab_size=model_config.get('vocab_size', 256),
            dropout=0.0,  # No dropout for inference
            mlp_internal_dim_multiplier=model_config.get('mlp_internal_dim_multiplier', 128)
        )

        # Store block_size separately (training param, not model param)
        block_size = run_config.get('block_size', 1024) if config_file.exists() else 1024

        # Create and load model
        model = BDH(bdh_config).to(device)

        # Load state dict, handling torch.compile prefix if present
        state_dict = checkpoint['model_state_dict']
        if any(k.startswith('_orig_mod.') for k in state_dict.keys()):
            state_dict = {k.replace('_orig_mod.', ''): v for k, v in state_dict.items()}
        model.load_state_dict(state_dict)
        model.eval()

        # Load tokenizer - check override first, then config, then default to byte-level
        tokenizer = None
        vocab_size = bdh_config.vocab_size

        # Determine tokenizer path: override > config > None (byte-level)
        if tokenizer_override and tokenizer_override != 'auto':
            # User selected a specific tokenizer
            dashboard_config = get_dashboard_config()
            tokenizer_info = dashboard_config.get_tokenizers().get(tokenizer_override, {})
            tokenizer_path = tokenizer_info.get('path')  # None for byte-level
        else:
            # Use config's tokenizer_path (auto mode)
            tokenizer_path = run_config.get('tokenizer_path') if config_file.exists() else None

        if tokenizer_path is not None:
            # Explicit tokenizer specified (optional - src/bdh_tokenizers not in git repo)
            try:
                from src.bdh_tokenizers import BDHTokenizer

                # Handle relative paths (relative to BDH root)
                tok_path = Path(tokenizer_path)
                if not tok_path.is_absolute():
                    tok_path = BDH_ROOT / tokenizer_path

                tokenizer = BDHTokenizer(tok_path)
            except Exception as e:
                print(f"Warning: Could not load tokenizer from {tokenizer_path}: {e}")
                tokenizer = None
        # If no tokenizer_path, use byte-level encoding

        # Cache the model
        _model_cache = {
            'model': model,
            'checkpoint_path': str(checkpoint_path),
            'config': bdh_config,
            'block_size': block_size,
            'device': device,
            'iteration': checkpoint.get('iteration', 'Unknown'),
            'experiment': experiment_name,
            'run': run_name,
            'tokenizer': tokenizer,
            'tokenizer_path': tokenizer_path,  # None = byte-level
            'vocab_size': vocab_size
        }

        return _model_cache, f"Model loaded successfully from {checkpoint_path.name}"

    except Exception as e:
        return None, f"Error loading model: {str(e)}"


def generate_text(prompt, max_tokens=100, temperature=0.8):
    """Generate text from prompt using cached model"""
    global _model_cache

    if _model_cache['model'] is None:
        return "", "No model loaded. Please load a checkpoint first."

    model = _model_cache['model']
    device = _model_cache['device']
    block_size = _model_cache['block_size']
    tokenizer = _model_cache['tokenizer']
    vocab_size = _model_cache['vocab_size']

    try:
        model.eval()

        # Encode prompt based on tokenizer type
        if tokenizer is not None:
            # BPE tokenizer
            token_ids = tokenizer.encode(prompt, add_special_tokens=False)
            input_ids = token_ids.copy()  # Keep as Python list
            eos_token = 3  # <eos> token ID
        else:
            # Byte-level encoding
            input_ids = [ord(c) for c in prompt]  # Keep as Python list
            eos_token = ord('\n')

        generated = []
        start_time = time.time()

        with torch.no_grad():
            for i in range(max_tokens):
                # Create tensor fresh each iteration (only last block_size tokens)
                context = input_ids[-block_size:] if len(input_ids) > block_size else input_ids
                tokens = torch.tensor([context], dtype=torch.long, device=device)

                # Get logits for next token
                full_logits, _ = model(tokens)
                # CRITICAL: Use .clone() to break reference to full tensor, then delete full tensor
                last_logits = (full_logits[0, -1, :] / max(temperature, 0.01)).clone()
                del full_logits  # Free the large tensor immediately

                # Sample from distribution
                probs = torch.softmax(last_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

                # Extract value immediately
                token_value = next_token.item()

                # Delete all GPU tensors
                del tokens, last_logits, probs, next_token

                # Append to Python lists (no GPU memory)
                generated.append(token_value)
                input_ids.append(token_value)

                # Stop on EOS or double newline
                if tokenizer is not None:
                    if token_value == eos_token:
                        break
                else:
                    if len(generated) >= 2 and generated[-1] == ord('\n') and generated[-2] == ord('\n'):
                        break

        elapsed = time.time() - start_time
        tokens_per_sec = len(generated) / elapsed if elapsed > 0 else 0

        # Decode based on tokenizer type
        if tokenizer is not None:
            generated_text = tokenizer.decode(generated, skip_special_tokens=True)
        else:
            generated_text = ''.join(chr(max(0, min(255, t))) for t in generated)

        stats = f"Generated {len(generated)} tokens in {elapsed:.2f}s ({tokens_per_sec:.1f} tok/s)"

        return generated_text, stats

    except Exception as e:
        return "", f"Generation error: {str(e)}"

    finally:
        # Clear CUDA cache after generation
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def unload_model():
    """Unload the cached model and free GPU memory"""
    global _model_cache

    if _model_cache['model'] is None:
        return "No model loaded"

    try:
        # Get device before clearing
        device = _model_cache['device']

        # Clear the model
        del _model_cache['model']

        # Reset cache
        _model_cache = {
            'model': None,
            'checkpoint_path': None,
            'config': None,
            'device': None,
            'tokenizer': None,
            'vocab_size': 256
        }

        # Force garbage collection and clear CUDA cache
        import gc
        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return f"Model unloaded from {device}"

    except Exception as e:
        return f"Error unloading model: {str(e)}"


# Helper to get GPU status for display
def get_gpu_status_banner():
    """Get banner showing inference GPU status"""
    try:
        config = get_dashboard_config()
        inference_gpu = config.get_inference_gpu()

        if inference_gpu is not None:
            return dbc.Alert([
                html.I(className="bi bi-gpu-card me-2"),
                f"Inference GPU: {inference_gpu.device_id} ({inference_gpu.name}, {inference_gpu.memory_gb:.0f}GB)"
            ], color="success", className="mb-3")
        else:
            # Check how many GPUs we have
            num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
            if num_gpus > 0:
                fallback = f"cuda:{num_gpus - 1}"
                return dbc.Alert([
                    html.I(className="bi bi-exclamation-triangle me-2"),
                    f"No inference GPU configured. Using fallback: {fallback}. ",
                    html.A("Configure GPUs", href="/config", className="alert-link")
                ], color="warning", className="mb-3")
            else:
                return dbc.Alert([
                    html.I(className="bi bi-cpu me-2"),
                    "No GPU available. Using CPU (slow)."
                ], color="info", className="mb-3")
    except Exception as e:
        return dbc.Alert([
            html.I(className="bi bi-x-circle me-2"),
            f"Error checking GPU config: {e}"
        ], color="danger", className="mb-3")


# Layout
layout = dbc.Container([
    dbc.Row([
        dbc.Col([
            html.H1([
                html.I(className="bi bi-terminal me-3"),
                "Checkpoint Tester"
            ]),
            html.P("Test model checkpoints during training", className="lead text-muted"),
            # GPU status banner
            html.Div(id='eval-gpu-status'),
            html.Hr(),
        ])
    ]),

    # Checkpoint Selection Row
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader([
                    html.I(className="bi bi-folder2-open me-2"),
                    "Select Checkpoint"
                ]),
                dbc.CardBody([
                    dbc.Row([
                        dbc.Col([
                            dbc.Label("Experiment"),
                            dcc.Dropdown(
                                id='eval-experiment-dropdown',
                                placeholder="Select experiment...",
                                className="mb-2"
                            ),
                        ], md=3),
                        dbc.Col([
                            dbc.Label("Run"),
                            dcc.Dropdown(
                                id='eval-run-dropdown',
                                placeholder="Select run...",
                                className="mb-2"
                            ),
                        ], md=3),
                        dbc.Col([
                            dbc.Label("Checkpoint"),
                            dcc.Dropdown(
                                id='eval-checkpoint-dropdown',
                                placeholder="Select checkpoint...",
                                className="mb-2"
                            ),
                        ], md=3),
                        dbc.Col([
                            dbc.Label("Tokenizer"),
                            dcc.Dropdown(
                                id='eval-tokenizer-dropdown',
                                placeholder="Auto (from config)",
                                className="mb-2"
                            ),
                        ], md=3),
                    ]),
                    dbc.Row([
                        dbc.Col([
                            dbc.Button([
                                html.I(className="bi bi-download me-2"),
                                "Load Model"
                            ], id='eval-load-btn', color="primary", className="mt-2"),
                            dbc.Button([
                                html.I(className="bi bi-x-circle me-2"),
                                "Unload Model"
                            ], id='eval-unload-btn', color="outline-danger", className="mt-2 ms-2"),
                            html.Span(id='eval-load-status', className="ms-3 text-muted")
                        ])
                    ]),
                ])
            ], className="mb-4"),
        ])
    ]),

    # Model Info Row (shown when model is loaded)
    dbc.Row([
        dbc.Col([
            html.Div(id='eval-model-info')
        ])
    ]),

    # Inference Row
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader([
                    html.I(className="bi bi-chat-text me-2"),
                    "Test Inference"
                ]),
                dbc.CardBody([
                    dbc.Row([
                        dbc.Col([
                            dbc.Label("Prompt"),
                            dbc.Textarea(
                                id='eval-prompt-input',
                                placeholder="Enter a prompt to test the model...",
                                style={'height': '100px'},
                                className="mb-3"
                            ),
                        ], md=12),
                    ]),
                    dbc.Row([
                        dbc.Col([
                            dbc.Label(f"Temperature: 0.8", id='eval-temp-label'),
                            dcc.Slider(
                                id='eval-temperature',
                                min=0.1,
                                max=2.0,
                                step=0.1,
                                value=0.8,
                                marks={0.1: '0.1', 0.5: '0.5', 1.0: '1.0', 1.5: '1.5', 2.0: '2.0'},
                                className="mb-3"
                            ),
                        ], md=6),
                        dbc.Col([
                            dbc.Label("Max Tokens"),
                            dbc.Input(
                                id='eval-max-tokens',
                                type='number',
                                value=100,
                                min=10,
                                max=500,
                                step=10,
                                className="mb-3"
                            ),
                        ], md=6),
                    ]),
                    dbc.Row([
                        dbc.Col([
                            dbc.Button([
                                html.I(className="bi bi-play-fill me-2"),
                                "Generate"
                            ], id='eval-generate-btn', color="success", size="lg"),
                        ])
                    ]),
                ])
            ], className="mb-4"),
        ])
    ]),

    # Output Row
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader([
                    html.I(className="bi bi-card-text me-2"),
                    "Output"
                ]),
                dbc.CardBody([
                    html.Div(id='eval-output', style={
                        'fontFamily': 'monospace',
                        'whiteSpace': 'pre-wrap',
                        'backgroundColor': '#f8f9fa',
                        'padding': '15px',
                        'borderRadius': '5px',
                        'minHeight': '150px',
                        'maxHeight': '400px',
                        'overflowY': 'auto'
                    }),
                    html.Hr(),
                    html.Small(id='eval-stats', className="text-muted")
                ])
            ]),
        ])
    ]),

    # Store for model state
    dcc.Store(id='eval-model-loaded', data=False),

], fluid=True)


# Callbacks

@callback(
    Output('eval-gpu-status', 'children'),
    Input('eval-gpu-status', 'id')  # Trigger on page load
)
def populate_gpu_status(_):
    """Show GPU status banner on page load"""
    return get_gpu_status_banner()


@callback(
    Output('eval-experiment-dropdown', 'options'),
    Input('eval-experiment-dropdown', 'id')  # Trigger on page load
)
def populate_experiments(_):
    """Populate experiment dropdown on page load"""
    experiments = get_experiments()
    return [{'label': exp, 'value': exp} for exp in experiments]


@callback(
    Output('eval-tokenizer-dropdown', 'options'),
    Output('eval-tokenizer-dropdown', 'value'),
    Input('eval-tokenizer-dropdown', 'id')  # Trigger on page load
)
def populate_tokenizers(_):
    """Populate tokenizer dropdown on page load"""
    config = get_dashboard_config()
    tokenizers = config.get_tokenizers()

    options = [{'label': 'Auto (from config)', 'value': 'auto'}]
    for name, info in tokenizers.items():
        desc = info.get('description', name)
        vocab = info.get('vocab_size', '?')
        options.append({
            'label': f"{name} ({vocab} vocab)",
            'value': name
        })

    return options, 'auto'  # Default to auto


@callback(
    Output('eval-run-dropdown', 'options'),
    Output('eval-run-dropdown', 'value'),
    Input('eval-experiment-dropdown', 'value')
)
def update_runs(experiment):
    """Update runs dropdown when experiment changes"""
    if not experiment:
        return [], None

    runs = get_runs(experiment)
    options = [{'label': run, 'value': run} for run in runs]

    # Auto-select first (most recent) run
    default_value = runs[0] if runs else None

    return options, default_value


@callback(
    Output('eval-checkpoint-dropdown', 'options'),
    Output('eval-checkpoint-dropdown', 'value'),
    Input('eval-run-dropdown', 'value'),
    State('eval-experiment-dropdown', 'value')
)
def update_checkpoints(run, experiment):
    """Update checkpoint dropdown when run changes"""
    if not experiment or not run:
        return [], None

    checkpoints = get_checkpoints(experiment, run)
    options = [{'label': cp, 'value': cp} for cp in checkpoints]

    # Auto-select "latest"
    default_value = "latest" if checkpoints else None

    return options, default_value


@callback(
    Output('eval-load-status', 'children'),
    Output('eval-model-info', 'children'),
    Output('eval-model-loaded', 'data'),
    Input('eval-load-btn', 'n_clicks'),
    Input('eval-unload-btn', 'n_clicks'),
    State('eval-experiment-dropdown', 'value'),
    State('eval-run-dropdown', 'value'),
    State('eval-checkpoint-dropdown', 'value'),
    State('eval-tokenizer-dropdown', 'value'),
    prevent_initial_call=True
)
def handle_model_load_unload(load_clicks, unload_clicks, experiment, run, checkpoint, tokenizer_selection):
    """Handle both load and unload button clicks"""
    from dash import ctx

    # Determine which button was clicked
    triggered_id = ctx.triggered_id

    # Handle unload
    if triggered_id == 'eval-unload-btn':
        message = unload_model()
        return html.Span([
            html.I(className="bi bi-box-arrow-right text-secondary me-2"),
            message
        ]), None, False

    # Handle load
    if triggered_id == 'eval-load-btn':
        if not load_clicks:
            return "", None, False

        result, message = load_model(experiment, run, checkpoint, tokenizer_selection)

        if result is None:
            return html.Span([
                html.I(className="bi bi-x-circle text-danger me-2"),
                message
            ]), None, False

        # Create model info card
        model_info = dbc.Card([
            dbc.CardBody([
                dbc.Row([
                    dbc.Col([
                        html.Div([
                            html.I(className="bi bi-check-circle text-success me-2"),
                            html.Strong("Model Loaded")
                        ], className="mb-2"),
                        html.Div([
                            dbc.Badge(f"Experiment: {result['experiment']}", color="primary", className="me-2"),
                            dbc.Badge(f"Run: {result['run']}", color="secondary", className="me-2"),
                            dbc.Badge(f"Iteration: {result['iteration']}", color="info", className="me-2"),
                            dbc.Badge(f"Device: {result['device']}", color="dark"),
                        ]),
                    ], md=8),
                    dbc.Col([
                        html.Div([
                            html.Small(f"Architecture: {result['config'].n_layer} layers × {result['config'].n_embd}D × {result['config'].n_head} heads", className="text-muted"),
                            html.Br(),
                            html.Small(f"Vocab: {result['vocab_size']:,} | Block: {result['block_size']}", className="text-muted"),
                            html.Br(),
                            html.Small(
                                f"Tokenizer: {Path(result['tokenizer_path']).name if result['tokenizer_path'] else 'byte-level (None)'}",
                                className="text-muted"
                            ),
                        ], className="text-end")
                    ], md=4),
                ])
            ])
        ], className="mb-4 border-success")

        return html.Span([
            html.I(className="bi bi-check-circle text-success me-2"),
            "Loaded!"
        ]), model_info, True

    return "", None, False


@callback(
    Output('eval-temp-label', 'children'),
    Input('eval-temperature', 'value')
)
def update_temp_label(value):
    """Update temperature label"""
    return f"Temperature: {value}"


@callback(
    Output('eval-output', 'children'),
    Output('eval-stats', 'children'),
    Input('eval-generate-btn', 'n_clicks'),
    State('eval-prompt-input', 'value'),
    State('eval-temperature', 'value'),
    State('eval-max-tokens', 'value'),
    State('eval-model-loaded', 'data'),
    prevent_initial_call=True
)
def run_generation(n_clicks, prompt, temperature, max_tokens, model_loaded):
    """Run text generation"""
    if not n_clicks:
        return "Output will appear here...", ""

    if not model_loaded:
        return html.Span([
            html.I(className="bi bi-exclamation-triangle text-warning me-2"),
            "Please load a model first"
        ], className="text-warning"), ""

    if not prompt or not prompt.strip():
        return html.Span([
            html.I(className="bi bi-exclamation-triangle text-warning me-2"),
            "Please enter a prompt"
        ], className="text-warning"), ""

    # Run generation
    generated, stats = generate_text(prompt.strip(), max_tokens=max_tokens, temperature=temperature)

    if not generated:
        return html.Span([
            html.I(className="bi bi-x-circle text-danger me-2"),
            stats  # Contains error message
        ], className="text-danger"), ""

    # Format output with prompt highlighted
    output = html.Div([
        html.Span(prompt, style={'color': '#0d6efd', 'fontWeight': 'bold'}),
        html.Span(generated, style={'color': '#198754'})
    ])

    return output, stats
