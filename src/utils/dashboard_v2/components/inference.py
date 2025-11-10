"""
Inference Component for BDH Dashboard v2

Text generation interface with BDH-correct terminology.
- "Iterations" not "Layers"
- Byte-level character encoding
- Hebbian state visualization
"""

from pathlib import Path
from typing import Dict, List
import torch
import sys

from dash import html, dcc, callback, Input, Output, State
import dash_bootstrap_components as dbc
import plotly.graph_objs as go

# Add BDH root to path
BDH_ROOT = Path(__file__).parent.parent.parent.parent.parent
sys.path.insert(0, str(BDH_ROOT))

try:
    from bdh import BDH, BDHConfig
    BDH_AVAILABLE = True
except ImportError:
    BDH_AVAILABLE = False


def get_available_devices() -> List[Dict[str, str]]:
    """Detect available GPUs + CPU"""
    devices = [{'label': 'CPU', 'value': 'cpu'}]

    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            name = torch.cuda.get_device_name(i)
            devices.append({
                'label': f'GPU {i}: {name}',
                'value': f'cuda:{i}'
            })

    return devices


def get_available_checkpoints(run_path: Path) -> List[Dict[str, str]]:
    """Find all checkpoints for this run"""
    checkpoints_dir = run_path / 'checkpoints'

    if not checkpoints_dir.exists():
        return []

    checkpoints = []
    for ckpt_file in sorted(checkpoints_dir.glob('*.pt'), reverse=True):  # Most recent first
        checkpoints.append({
            'label': ckpt_file.stem,
            'value': str(ckpt_file)
        })

    return checkpoints


def create_inference_interface(run_path: Path, config: Dict) -> html.Div:
    """
    Create inference interface for experiment.

    BDH-specific:
    - Character-level generation (vocab_size=256)
    - N iterations through shared encoder per token
    - Hebbian state maintains context
    """
    devices = get_available_devices()
    default_device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    checkpoints = get_available_checkpoints(run_path)

    if not checkpoints:
        return dbc.Alert([
            html.H4("No Checkpoints Available", className="alert-heading"),
            html.P("Training needs to progress further before checkpoints are saved."),
            html.Hr(),
            html.P(f"Checkpoints will appear in: {run_path / 'checkpoints'}", className="mb-0 small")
        ], color="info")

    n_iterations = config.get('model', {}).get('n_layer', 12)

    return html.Div([
        # Info Banner
        dbc.Alert([
            html.H5([html.I(className="bi bi-chat-dots me-2"), "Text Generation"], className="alert-heading"),
            html.P([
                "Test model generation with real-time monitoring. ",
                f"Model processes each token through {n_iterations} iterations of the shared encoder."
            ], className="mb-0")
        ], color="info", className="mb-3"),

        dbc.Row([
            # Left: Generation Interface
            dbc.Col([
                # Model Configuration
                dbc.Card([
                    dbc.CardHeader("Model Configuration"),
                    dbc.CardBody([
                        html.Label("Device:"),
                        dcc.Dropdown(
                            id='inf-device',
                            options=devices,
                            value=default_device,
                            clearable=False,
                            className="mb-3"
                        ),

                        html.Label("Checkpoint:"),
                        dcc.Dropdown(
                            id='inf-checkpoint',
                            options=checkpoints,
                            value=checkpoints[0]['value'] if checkpoints else None,
                            clearable=False,
                            className="mb-3"
                        ),

                        dbc.ButtonGroup([
                            dbc.Button("Load Model", id='inf-load-btn', color="primary"),
                            dbc.Button("Unload", id='inf-unload-btn', color="danger", outline=True)
                        ], className="d-grid")
                    ])
                ], className="mb-3"),

                # Model Status
                html.Div(id='inf-status', className="mb-3"),

                # Generation Controls
                dbc.Card([
                    dbc.CardHeader("Generation Settings"),
                    dbc.CardBody([
                        html.Label("Max Tokens:"),
                        dbc.Input(id='inf-max-tokens', type='number', value=200, min=10, max=1000, className="mb-3"),

                        html.Label("Temperature:"),
                        dbc.Input(id='inf-temperature', type='number', value=1.0, min=0.1, max=2.0, step=0.1, className="mb-3"),

                        html.Label("Prompt:"),
                        dbc.Textarea(
                            id='inf-prompt',
                            placeholder='Enter your prompt...',
                            style={'height': '120px'},
                            className="mb-3"
                        ),

                        dbc.Button(
                            [html.I(className="bi bi-play-fill me-2"), "Generate"],
                            id='inf-generate-btn',
                            color="success",
                            size="lg",
                            className="w-100",
                            disabled=True
                        )
                    ])
                ], className="mb-3"),

                # Output
                dbc.Card([
                    dbc.CardHeader("Generated Output"),
                    dbc.CardBody([
                        html.Pre(
                            id='inf-output',
                            style={
                                'minHeight': '200px',
                                'maxHeight': '400px',
                                'overflowY': 'scroll',
                                'whiteSpace': 'pre-wrap',
                                'backgroundColor': '#f8f9fa',
                                'padding': '10px',
                                'borderRadius': '4px'
                            },
                            children="Generated text will appear here..."
                        )
                    ])
                ])

            ], md=6),

            # Right: Stats and Monitoring
            dbc.Col([
                # Generation Stats
                dbc.Card([
                    dbc.CardHeader("Generation Statistics"),
                    dbc.CardBody([
                        dbc.Row([
                            dbc.Col([
                                html.H6("Tokens Generated", className="text-muted"),
                                html.H3(id='inf-tokens-generated', children="—")
                            ], md=6),
                            dbc.Col([
                                html.H6("Generation Time", className="text-muted"),
                                html.H3(id='inf-gen-time', children="—")
                            ], md=6)
                        ])
                    ])
                ], className="mb-3"),

                # BDH Architecture Info
                dbc.Card([
                    dbc.CardHeader("BDH Architecture"),
                    dbc.CardBody([
                        html.P([
                            html.Strong("Iterations: "),
                            f"{n_iterations} (passes through shared encoder)"
                        ]),
                        html.P([
                            html.Strong("Encoding: "),
                            "Byte-level (vocab_size=256, 1 char = 1 token)"
                        ]),
                        html.P([
                            html.Strong("Context: "),
                            "Unlimited (Hebbian state maintains long-range dependencies)"
                        ], className="mb-0")
                    ])
                ], className="mb-3"),

                # Generation Tips
                dbc.Card([
                    dbc.CardHeader("Generation Tips"),
                    dbc.CardBody([
                        html.Ul([
                            html.Li("Temperature 0.7-1.0: Balanced creativity"),
                            html.Li("Temperature >1.0: More random/creative"),
                            html.Li("Temperature <0.7: More conservative/repetitive"),
                            html.Li("Character-level: May generate incomplete words at boundaries"),
                            html.Li("First generations may be slow (model loading)")
                        ], className="small mb-0")
                    ])
                ])

            ], md=6)
        ])

        # Note: inf-model-store is defined at page level to persist across tab switches
    ])


# Global model cache (for this process)
_MODEL_CACHE = {}


@callback(
    Output('inf-status', 'children', allow_duplicate=True),
    Output('inf-generate-btn', 'disabled', allow_duplicate=True),
    Input('inf-model-store', 'data'),
    prevent_initial_call='initial_duplicate'
)
def restore_ui_state(model_data):
    """Restore UI state from stored model data (after tab switch)"""
    if model_data and model_data.get('loaded') and 'model' in _MODEL_CACHE:
        # Model is still loaded in cache
        device = model_data.get('device', 'unknown')
        checkpoint = _MODEL_CACHE.get('checkpoint', 'unknown')
        model = _MODEL_CACHE['model']
        n_params = sum(p.numel() for p in model.parameters())

        return (
            dbc.Alert([
                html.I(className="bi bi-check-circle me-2"),
                f"Model loaded: {checkpoint} ({n_params:,} params) on {device}"
            ], color="success"),
            False  # Enable generate button
        )

    # No model loaded
    return dbc.Alert("Click 'Load Model' to begin", color="light"), True


@callback(
    Output('inf-status', 'children', allow_duplicate=True),
    Output('inf-generate-btn', 'disabled', allow_duplicate=True),
    Output('inf-model-store', 'data'),
    Input('inf-load-btn', 'n_clicks'),
    Input('inf-unload-btn', 'n_clicks'),
    State('inf-checkpoint', 'value'),
    State('inf-device', 'value'),
    prevent_initial_call=True
)
def handle_model_loading(load_clicks, unload_clicks, checkpoint_path, device):
    """Load or unload model"""
    from dash import ctx

    if not BDH_AVAILABLE:
        return dbc.Alert("BDH model not available", color="danger"), True, None

    # Determine which button was clicked
    button_id = ctx.triggered_id

    if button_id == 'inf-unload-btn':
        # Unload model
        _MODEL_CACHE.clear()
        torch.cuda.empty_cache()
        return dbc.Alert("Model unloaded", color="info"), True, None

    if button_id == 'inf-load-btn':
        if not checkpoint_path:
            return dbc.Alert("Select a checkpoint first", color="warning"), True, None

        try:
            # Load checkpoint
            checkpoint = torch.load(checkpoint_path, map_location='cpu')

            # Build config
            config_dict = checkpoint.get('config', {})
            if 'model' not in config_dict:
                return dbc.Alert("No model config in checkpoint", color="danger"), True, None

            m = config_dict['model']
            config = BDHConfig(
                n_layer=m.get('n_layer', 6),
                n_embd=m.get('n_embd', 256),
                n_head=m.get('n_head', 4),
                vocab_size=m.get('vocab_size', 256),
                dropout=0.0
            )

            # Initialize model
            model = BDH(config)
            model.load_state_dict(checkpoint['model_state_dict'])
            model = model.to(device)
            model.eval()

            # Cache model
            _MODEL_CACHE['model'] = model
            _MODEL_CACHE['device'] = device
            _MODEL_CACHE['checkpoint'] = Path(checkpoint_path).stem

            # Get param count
            n_params = sum(p.numel() for p in model.parameters())

            return (
                dbc.Alert([
                    html.I(className="bi bi-check-circle me-2"),
                    f"Model loaded: {Path(checkpoint_path).stem} ({n_params:,} params) on {device}"
                ], color="success"),
                False,  # Enable generate button
                {'loaded': True, 'device': device, 'checkpoint': Path(checkpoint_path).stem}
            )

        except Exception as e:
            _MODEL_CACHE.clear()
            return dbc.Alert(f"Error loading model: {str(e)}", color="danger"), True, None

    return dbc.Alert("Click 'Load Model' to begin", color="light"), True, None


@callback(
    Output('inf-output', 'children'),
    Output('inf-tokens-generated', 'children'),
    Output('inf-gen-time', 'children'),
    Input('inf-generate-btn', 'n_clicks'),
    State('inf-prompt', 'value'),
    State('inf-max-tokens', 'value'),
    State('inf-temperature', 'value'),
    State('inf-model-store', 'data'),
    prevent_initial_call=True
)
def generate_text(n_clicks, prompt, max_tokens, temperature, model_data):
    """Generate text from prompt"""
    import time

    if not model_data or not model_data.get('loaded'):
        return "⚠️ Load a model first", "—", "—"

    if not prompt:
        return "⚠️ Enter a prompt", "—", "—"

    if 'model' not in _MODEL_CACHE:
        return "⚠️ Model not found in cache. Click 'Load Model' again.", "—", "—"

    try:
        model = _MODEL_CACHE['model']
        device = _MODEL_CACHE['device']

        # Encode prompt (byte-level)
        prompt_tokens = torch.tensor(
            [ord(c) % 256 for c in prompt],
            dtype=torch.long
        ).unsqueeze(0).to(device)

        # Generate
        start_time = time.time()
        with torch.no_grad():
            output_tokens = model.generate(
                prompt_tokens,
                max_new_tokens=max_tokens,
                temperature=temperature
            )
        gen_time = time.time() - start_time

        # Decode
        output_text = ''.join([chr(int(t)) for t in output_tokens[0].cpu().numpy()])

        tokens_generated = len(output_tokens[0]) - len(prompt_tokens[0])

        return (
            output_text,
            f"{tokens_generated}",
            f"{gen_time:.2f}s"
        )

    except Exception as e:
        return f"❌ Generation error: {str(e)}", "—", "—"
