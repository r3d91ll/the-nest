"""
Inference Tab - Text Generation

Test model generation quality directly from the dashboard.

BDH-Specific:
- Unlimited sequence length (recurrent Hebbian state)
- Generation continues through N iterations per token
- No KV-cache (attention state is the memory)
"""

import dash
from dash import html, dcc, callback, Input, Output, State
import dash_bootstrap_components as dbc
from pathlib import Path
import json
import torch
import sys

# Add BDH root to path for model imports
BDH_ROOT = Path(__file__).parent.parent.parent.parent.parent
sys.path.insert(0, str(BDH_ROOT))

try:
    from bdh import BDH, BDHConfig
    BDH_AVAILABLE = True
except ImportError:
    BDH_AVAILABLE = False

dash.register_page(__name__, path='/inference')


def load_model(checkpoint_path):
    """Load BDH model from checkpoint"""
    if not BDH_AVAILABLE:
        return None, "BDH model not available"

    try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu')

        # Get config from checkpoint
        config_dict = checkpoint.get('config', {})
        if 'model' in config_dict:
            model_cfg = config_dict['model']
            config = BDHConfig(
                n_layer=model_cfg.get('n_layer', 6),
                n_embd=model_cfg.get('n_embd', 256),
                n_head=model_cfg.get('n_head', 4),
                vocab_size=model_cfg.get('vocab_size', 256),
                dropout=0.0  # Inference mode
            )
        else:
            return None, "No model config in checkpoint"

        # Initialize model
        model = BDH(config)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()

        return model, None

    except Exception as e:
        return None, f"Error loading model: {str(e)}"


def generate_text(model, prompt, max_tokens=200, temperature=1.0, device='cpu'):
    """
    Generate text from prompt.

    BDH-specific:
    - Character-level generation (vocab_size=256)
    - Each token processed through N iterations
    - Hebbian state maintains context
    """
    if model is None:
        return "Model not loaded"

    try:
        model = model.to(device)

        # Encode prompt (byte-level)
        prompt_tokens = torch.tensor([ord(c) % 256 for c in prompt], dtype=torch.long).unsqueeze(0).to(device)

        # Generate
        with torch.no_grad():
            output_tokens = model.generate(
                prompt_tokens,
                max_new_tokens=max_tokens,
                temperature=temperature
            )

        # Decode (byte-level)
        output_text = ''.join([chr(int(t)) for t in output_tokens[0].cpu().numpy()])

        return output_text

    except Exception as e:
        return f"Generation error: {str(e)}"


# Layout
layout = html.Div([
    dcc.Location(id='inference-url', refresh=False),
    dcc.Store(id='loaded-model-store'),  # Store loaded model info

    dbc.Row([
        dbc.Col([
            html.H2([
                html.I(className="bi bi-chat-dots me-3"),
                "Text Generation (Inference)"
            ]),
            html.P("Test model generation quality with custom prompts", className="lead text-muted"),
            html.Hr()
        ])
    ]),

    # Model loading section
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Model Selection"),
                dbc.CardBody([
                    html.Div(id='inference-model-info'),
                    html.Hr(),
                    dbc.Row([
                        dbc.Col([
                            dbc.Label("Checkpoint:"),
                            dcc.Dropdown(
                                id='checkpoint-selector',
                                placeholder="Select checkpoint...",
                                className="mb-2"
                            ),
                        ], md=8),
                        dbc.Col([
                            dbc.Button(
                                [html.I(className="bi bi-upload me-2"), "Load Model"],
                                id='load-model-btn',
                                color="primary",
                                className="w-100"
                            )
                        ], md=4)
                    ]),
                    html.Div(id='model-load-status', className="mt-2")
                ])
            ], className="mb-3")
        ])
    ]),

    # Generation interface
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Text Generation"),
                dbc.CardBody([
                    dbc.Row([
                        dbc.Col([
                            dbc.Label("Prompt:"),
                            dbc.Textarea(
                                id='generation-prompt',
                                placeholder="Enter your prompt here...",
                                style={'height': '100px'},
                                className="mb-3"
                            ),
                        ], md=12)
                    ]),

                    dbc.Row([
                        dbc.Col([
                            dbc.Label("Max Tokens:"),
                            dbc.Input(
                                id='max-tokens',
                                type='number',
                                value=200,
                                min=10,
                                max=1000,
                                step=10
                            )
                        ], md=4),
                        dbc.Col([
                            dbc.Label("Temperature:"),
                            dbc.Input(
                                id='temperature',
                                type='number',
                                value=1.0,
                                min=0.1,
                                max=2.0,
                                step=0.1
                            )
                        ], md=4),
                        dbc.Col([
                            dbc.Label("Device:"),
                            dcc.Dropdown(
                                id='device-selector',
                                options=[
                                    {'label': 'CPU', 'value': 'cpu'},
                                    {'label': 'CUDA (GPU)', 'value': 'cuda'}
                                ],
                                value='cpu'
                            )
                        ], md=4),
                    ], className="mb-3"),

                    dbc.Button(
                        [html.I(className="bi bi-play-fill me-2"), "Generate"],
                        id='generate-btn',
                        color="success",
                        size="lg",
                        className="w-100 mb-3"
                    ),

                    html.Hr(),

                    dbc.Label("Generated Output:"),
                    html.Pre(
                        id='generation-output',
                        className="bg-light p-3",
                        style={'minHeight': '200px', 'whiteSpace': 'pre-wrap'}
                    )
                ])
            ])
        ])
    ]),

    # BDH-specific notes
    dbc.Row([
        dbc.Col([
            dbc.Alert([
                html.H5([html.I(className="bi bi-info-circle me-2"), "BDH Generation Notes"], className="alert-heading"),
                html.P([
                    html.Strong("Character-Level Generation: "),
                    "BDH uses byte-level encoding (vocab_size=256). Each character is a separate token."
                ], className="mb-2"),
                html.P([
                    html.Strong("Iteration Processing: "),
                    f"Each token is processed through N iterations of the shared encoder/decoder."
                ], className="mb-2"),
                html.P([
                    html.Strong("Unlimited Sequence: "),
                    "Unlike Transformers, BDH has no context window limit. Hebbian attention state maintains long-range dependencies."
                ], className="mb-0")
            ], color="info", className="mt-3")
        ])
    ])
])


@callback(
    Output('inference-model-info', 'children'),
    Output('checkpoint-selector', 'options'),
    Input('inference-url', 'search')
)
def load_experiment_info(search):
    """Load experiment info and available checkpoints"""
    if not search or '?path=' not in search:
        return dbc.Alert("No experiment selected. Go to an experiment detail page first.", color="warning"), []

    exp_path = search.split('?path=')[1]

    # Get latest run
    runs_dir = Path(exp_path) / "runs"
    if not runs_dir.exists():
        return dbc.Alert("No runs found", color="warning"), []

    runs = sorted([r for r in runs_dir.iterdir() if r.is_dir()], key=lambda r: r.stat().st_mtime, reverse=True)
    if not runs:
        return dbc.Alert("No runs found", color="warning"), []

    latest_run = runs[0]

    # Load config
    config_file = latest_run / "config.json"
    if config_file.exists():
        try:
            with open(config_file) as f:
                config = json.load(f)
        except:
            config = {}
    else:
        config = {}

    # Model info
    model_info = []
    if 'model' in config:
        m = config['model']
        model_info.append(html.P([
            html.Strong("Architecture: "),
            f"{m.get('n_layer', '?')} iterations × {m.get('n_embd', '?')}D × {m.get('n_head', '?')} heads"
        ], className="mb-1"))
        model_info.append(html.P([
            html.Strong("Vocab Size: "),
            f"{m.get('vocab_size', '?')} (byte-level)"
        ], className="mb-1"))

    model_info.append(html.P([
        html.Strong("Run: "),
        latest_run.name
    ], className="mb-0"))

    # Find checkpoints
    checkpoint_dir = latest_run / "checkpoints"
    checkpoint_options = []

    if checkpoint_dir.exists():
        checkpoints = sorted(checkpoint_dir.glob("*.pt"))
        for ckpt in checkpoints:
            checkpoint_options.append({
                'label': ckpt.name,
                'value': str(ckpt)
            })

    if not checkpoint_options:
        return (
            html.Div(model_info + [
                html.Hr(),
                dbc.Alert("No checkpoints found. Model needs to train longer.", color="warning", className="mb-0")
            ]),
            []
        )

    return html.Div(model_info), checkpoint_options


@callback(
    Output('model-load-status', 'children'),
    Output('loaded-model-store', 'data'),
    Input('load-model-btn', 'n_clicks'),
    State('checkpoint-selector', 'value'),
    prevent_initial_call=True
)
def load_model_callback(n_clicks, checkpoint_path):
    """Load selected checkpoint"""
    if not checkpoint_path:
        return dbc.Alert("Please select a checkpoint", color="warning"), None

    if not BDH_AVAILABLE:
        return dbc.Alert("BDH model not available. Check imports.", color="danger"), None

    # Try to load model (just validate, don't keep in memory)
    try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu')

        return (
            dbc.Alert([
                html.I(className="bi bi-check-circle me-2"),
                f"Model loaded successfully from {Path(checkpoint_path).name}"
            ], color="success"),
            {'checkpoint_path': checkpoint_path}
        )

    except Exception as e:
        return dbc.Alert(f"Error loading model: {str(e)}", color="danger"), None


@callback(
    Output('generation-output', 'children'),
    Input('generate-btn', 'n_clicks'),
    State('loaded-model-store', 'data'),
    State('generation-prompt', 'value'),
    State('max-tokens', 'value'),
    State('temperature', 'value'),
    State('device-selector', 'value'),
    prevent_initial_call=True
)
def generate_callback(n_clicks, model_data, prompt, max_tokens, temperature, device):
    """Generate text from prompt"""
    if not model_data or 'checkpoint_path' not in model_data:
        return "❌ Please load a model first"

    if not prompt:
        return "❌ Please enter a prompt"

    # Load model
    model, error = load_model(model_data['checkpoint_path'])
    if error:
        return f"❌ {error}"

    # Check CUDA availability
    if device == 'cuda' and not torch.cuda.is_available():
        device = 'cpu'
        prefix = "⚠️ CUDA not available, using CPU\n\n"
    else:
        prefix = ""

    # Generate
    output = generate_text(model, prompt, max_tokens, temperature, device)

    return prefix + output
