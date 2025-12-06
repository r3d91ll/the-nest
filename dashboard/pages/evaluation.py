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


def detect_model_type(experiment_name, run_name):
    """Detect whether this is a BDH or Atlas model based on config"""
    # Check experiment-level config.yaml first
    exp_config_file = EXPERIMENTS_DIR / experiment_name / "config.yaml"
    if exp_config_file.exists():
        try:
            import yaml
            with open(exp_config_file) as f:
                exp_config = yaml.safe_load(f)
                model_type = exp_config.get('model_type', 'bdh')
                return model_type.lower()
        except:
            pass

    # Check run-level config.json
    run_config_file = EXPERIMENTS_DIR / experiment_name / "runs" / run_name / "config.json"
    if run_config_file.exists():
        try:
            with open(run_config_file) as f:
                run_config = json.load(f)
                model_type = run_config.get('model_type', 'bdh')
                return model_type.lower()
        except:
            pass

    # Default to BDH for backwards compatibility
    return 'bdh'


def load_model(experiment_name, run_name, checkpoint_name, tokenizer_override=None):
    """Load a checkpoint into memory (supports both BDH and Atlas models)"""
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

    # Detect model type
    model_type = detect_model_type(experiment_name, run_name)

    try:
        # Get inference GPU from config
        config = get_dashboard_config()
        inference_gpu = config.get_inference_gpu()

        if inference_gpu is not None:
            device = inference_gpu.device_id
            print(f"[DEBUG] Using configured inference GPU: {device}")
        elif torch.cuda.is_available():
            num_gpus = torch.cuda.device_count()
            device = f'cuda:{num_gpus - 1}' if num_gpus > 0 else 'cpu'
            print(f"Warning: No inference GPU configured. Using fallback: {device}")
        else:
            device = 'cpu'

        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

        # Get config from checkpoint or config files
        config_file = EXPERIMENTS_DIR / experiment_name / "runs" / run_name / "config.json"
        exp_config_file = EXPERIMENTS_DIR / experiment_name / "config.yaml"

        run_config = {}
        model_config = {}

        if config_file.exists():
            with open(config_file) as f:
                run_config = json.load(f)
                model_config = run_config.get('model', {})

        if not model_config and exp_config_file.exists():
            try:
                import yaml
                with open(exp_config_file) as f:
                    exp_config = yaml.safe_load(f)
                    model_config = exp_config.get('model', {})
                    run_config = exp_config
            except:
                pass

        if not model_config:
            model_config = checkpoint.get('config', {}).get('model', {})

        # Load based on model type
        if model_type == 'atlas':
            model, model_cfg, vocab_size, block_size = _load_atlas_model(
                checkpoint, model_config, run_config, device
            )
        else:
            model, model_cfg, vocab_size, block_size = _load_bdh_model(
                checkpoint, model_config, run_config, device
            )

        model.eval()

        # Load tokenizer
        tokenizer = None
        tokenizer_path = None

        if tokenizer_override and tokenizer_override != 'auto':
            dashboard_config = get_dashboard_config()
            tokenizer_info = dashboard_config.get_tokenizers().get(tokenizer_override, {})
            tokenizer_path = tokenizer_info.get('path')
        else:
            tokenizer_path = run_config.get('tokenizer_path') or run_config.get('data', {}).get('tokenizer')

        if tokenizer_path is not None:
            try:
                from src.bdh_tokenizers import BDHTokenizer
                tok_path = Path(tokenizer_path)
                if not tok_path.is_absolute():
                    tok_path = BDH_ROOT / tokenizer_path
                tokenizer = BDHTokenizer(tok_path)
            except Exception as e:
                print(f"Warning: Could not load tokenizer from {tokenizer_path}: {e}")
                tokenizer = None

        # Cache the model
        _model_cache = {
            'model': model,
            'model_type': model_type,
            'checkpoint_path': str(checkpoint_path),
            'config': model_cfg,
            'block_size': block_size,
            'device': device,
            'iteration': checkpoint.get('iteration', checkpoint.get('step', 'Unknown')),
            'experiment': experiment_name,
            'run': run_name,
            'tokenizer': tokenizer,
            'tokenizer_path': tokenizer_path,
            'vocab_size': vocab_size
        }

        return _model_cache, f"{model_type.upper()} model loaded successfully from {checkpoint_path.name}"

    except Exception as e:
        import traceback
        traceback.print_exc()
        return None, f"Error loading model: {str(e)}"


def _load_bdh_model(checkpoint, model_config, run_config, device):
    """Load a BDH model from checkpoint"""
    from models.bdh import BDH, BDHConfig

    bdh_config = BDHConfig(
        n_embd=model_config.get('n_embd', 256),
        n_layer=model_config.get('n_layer', 6),
        n_head=model_config.get('n_head', 4),
        vocab_size=model_config.get('vocab_size', 256),
        dropout=0.0,
        mlp_internal_dim_multiplier=model_config.get('mlp_internal_dim_multiplier', 128)
    )

    block_size = run_config.get('block_size', 1024)
    model = BDH(bdh_config).to(device)

    state_dict = checkpoint['model_state_dict']
    if any(k.startswith('_orig_mod.') for k in state_dict.keys()):
        state_dict = {k.replace('_orig_mod.', ''): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict)

    return model, bdh_config, bdh_config.vocab_size, block_size


def _load_atlas_model(checkpoint, model_config, run_config, device):
    """Load an Atlas model from checkpoint"""
    # Add Todd_Atlas to path
    atlas_path = Path("/home/todd/olympus/git-repos/Todd_Atlas")
    if str(atlas_path) not in sys.path:
        sys.path.insert(0, str(atlas_path))

    from titans_atlas.models.atlas import Atlas
    from titans_atlas.configs import AtlasConfig, AttentionConfig, MemoryConfig

    # Get config sections
    attn_config = run_config.get('attention', {})
    mem_config = run_config.get('memory', {})

    # Note: AtlasConfig uses 'memory' and 'attention', not 'memory_config'/'attention_config'
    atlas_config = AtlasConfig(
        d_model=model_config.get('d_model', 512),
        num_layers=model_config.get('num_layers', 6),
        vocab_size=model_config.get('vocab_size', 32000),
        max_seq_len=model_config.get('max_seq_len', 1024),
        ffn_hidden_dim=model_config.get('ffn_hidden_dim', 2048),
        dropout=0.0,
        context_window=model_config.get('context_window', 64),
        polynomial_degree=model_config.get('polynomial_degree', 2),
        memory=MemoryConfig(
            d_key=mem_config.get('d_key', 64),
            d_value=mem_config.get('d_value', 64),
            num_memory_layers=mem_config.get('num_memory_layers', 2),
        ),
        attention=AttentionConfig(
            num_heads=attn_config.get('num_heads', 8),
            d_head=attn_config.get('d_head', 64),
            window_size=attn_config.get('window_size', 512),
            use_rotary_embeddings=attn_config.get('use_rotary_embeddings', True),
        ),
    )

    block_size = run_config.get('training', {}).get('seq_length', 256)
    model = Atlas(atlas_config).to(device)

    state_dict = checkpoint['model_state_dict']
    if any(k.startswith('_orig_mod.') for k in state_dict.keys()):
        state_dict = {k.replace('_orig_mod.', ''): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict)

    return model, atlas_config, atlas_config.vocab_size, block_size


def _format_architecture_info(result):
    """Format architecture info string based on model type"""
    model_type = result.get('model_type', 'bdh')
    config = result['config']

    if model_type == 'atlas':
        # Atlas config uses d_model, num_layers, attention.num_heads
        d_model = getattr(config, 'd_model', 512)
        num_layers = getattr(config, 'num_layers', 6)
        # AtlasConfig uses 'attention' not 'attention_config'
        num_heads = getattr(config.attention, 'num_heads', 8) if hasattr(config, 'attention') else 8
        return f"Architecture: {num_layers} layers × {d_model}D × {num_heads} heads (Atlas)"
    else:
        # BDH config uses n_embd, n_layer, n_head
        n_embd = getattr(config, 'n_embd', 256)
        n_layer = getattr(config, 'n_layer', 6)
        n_head = getattr(config, 'n_head', 4)
        return f"Architecture: {n_layer} layers × {n_embd}D × {n_head} heads (BDH)"


def generate_text(prompt, max_tokens=100, temperature=0.8):
    """Generate text from prompt using cached model (supports BDH and Atlas)"""
    global _model_cache

    if _model_cache['model'] is None:
        return "", "No model loaded. Please load a checkpoint first."

    model = _model_cache['model']
    model_type = _model_cache.get('model_type', 'bdh')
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
            eos_token = 3  # <eos> token ID
        else:
            # Byte-level encoding
            token_ids = [ord(c) for c in prompt]
            eos_token = ord('\n')

        start_time = time.time()

        # Use Atlas's built-in generate method for proper memory handling
        if model_type == 'atlas':
            generated, stats = _generate_atlas(model, token_ids, max_tokens, temperature, device, tokenizer, eos_token)
        else:
            generated, stats = _generate_bdh(model, token_ids, max_tokens, temperature, device, block_size, tokenizer, eos_token)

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
        import traceback
        traceback.print_exc()
        return "", f"Generation error: {str(e)}"

    finally:
        # Clear CUDA cache after generation
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _generate_atlas(model, token_ids, max_tokens, temperature, device, tokenizer, eos_token):
    """Generate using Atlas model with proper memory state handling"""
    import torch.nn.functional as F

    input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
    memory_states = None
    generated = []

    with torch.no_grad():
        for _ in range(max_tokens):
            # Pass full sequence with memory states
            outputs = model(input_ids, memory_states=memory_states)
            logits = outputs['logits'][:, -1, :].float() / max(temperature, 0.01)
            memory_states = outputs.get('memory_states')

            # Handle NaN/inf
            if torch.isnan(logits).any() or torch.isinf(logits).any():
                logits = torch.where(
                    torch.isnan(logits) | torch.isinf(logits),
                    torch.tensor(-1e9, device=logits.device),
                    logits
                )

            # Top-k sampling for better quality (k=50)
            top_k = 50
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = float('-inf')

            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            token_value = next_token.item()
            generated.append(token_value)

            # Append to input_ids for next iteration
            input_ids = torch.cat([input_ids, next_token], dim=1)

            # Stop on EOS
            if tokenizer is not None and token_value == eos_token:
                break
            elif tokenizer is None and len(generated) >= 2 and generated[-1] == ord('\n') and generated[-2] == ord('\n'):
                break

    return generated, ""


def _generate_bdh(model, token_ids, max_tokens, temperature, device, block_size, tokenizer, eos_token):
    """Generate using BDH model"""
    input_ids = token_ids.copy()
    generated = []

    with torch.no_grad():
        for _ in range(max_tokens):
            # Only use last block_size tokens
            context = input_ids[-block_size:] if len(input_ids) > block_size else input_ids
            tokens = torch.tensor([context], dtype=torch.long, device=device)

            full_logits, _ = model(tokens)
            last_logits = (full_logits[0, -1, :].float() / max(temperature, 0.01)).clone()
            del full_logits

            # Handle NaN/inf
            if torch.isnan(last_logits).any() or torch.isinf(last_logits).any():
                last_logits = torch.where(
                    torch.isnan(last_logits) | torch.isinf(last_logits),
                    torch.tensor(-1e9, device=last_logits.device),
                    last_logits
                )

            probs = torch.softmax(last_logits, dim=-1)
            probs = torch.clamp(probs, min=1e-9)
            probs = probs / probs.sum()

            next_token = torch.multinomial(probs, num_samples=1)
            token_value = next_token.item()

            del tokens, last_logits, probs, next_token

            generated.append(token_value)
            input_ids.append(token_value)

            # Stop on EOS
            if tokenizer is not None and token_value == eos_token:
                break
            elif tokenizer is None and len(generated) >= 2 and generated[-1] == ord('\n') and generated[-2] == ord('\n'):
                break

    return generated, ""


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
                            html.Small(_format_architecture_info(result), className="text-muted"),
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
