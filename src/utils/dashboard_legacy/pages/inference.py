#!/usr/bin/env python3
"""
Inference/Chat Page

Simple chat interface for testing trained model checkpoints.
"""

import json
import torch
from pathlib import Path
from dash import html, dcc, callback, Input, Output, State, register_page
import dash_bootstrap_components as dbc
import sys

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from bdh import BDH, BDHConfig
from src.data.char_tokenizer import CharTokenizer

register_page(__name__, path="/inference", name="Inference")

# Global state for loaded model
loaded_model = None
loaded_config = None
loaded_checkpoint_path = None
tokenizer = CharTokenizer()

def layout():
    """Create inference page layout."""
    # Discover all available checkpoints
    experiments_dir = PROJECT_ROOT / 'experiments'
    checkpoints = []

    for exp_dir in experiments_dir.glob('*/runs/*/checkpoints/*.pt'):
        if exp_dir.name != 'final.pt':
            rel_path = exp_dir.relative_to(PROJECT_ROOT)
            experiment_name = rel_path.parts[1]
            run_name = rel_path.parts[3]
            checkpoint_name = exp_dir.name

            checkpoints.append({
                'label': f"{experiment_name} / {run_name} / {checkpoint_name}",
                'value': str(exp_dir)
            })

    # Sort by experiment and checkpoint iteration
    checkpoints.sort(key=lambda x: x['label'])

    return dbc.Container([
        dbc.Row([
            dbc.Col([
                html.H2([
                    html.I(className="bi bi-chat-dots me-2"),
                    "Model Inference & Chat"
                ]),
                html.P("Load a checkpoint and test it with interactive text generation", className="text-muted")
            ])
        ], className="mb-4"),

        # Checkpoint selector
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H5("1. Select Checkpoint", className="mb-3"),
                        dbc.Label("Choose a trained checkpoint:"),
                        dcc.Dropdown(
                            id='checkpoint-selector',
                            options=checkpoints,
                            placeholder="Select a checkpoint...",
                            className="mb-3"
                        ),
                        dbc.Button(
                            [html.I(className="bi bi-cloud-download me-2"), "Load Model"],
                            id='load-model-btn',
                            color="primary",
                            className="me-2"
                        ),
                        html.Div(id='model-status', className="mt-3")
                    ])
                ])
            ], width=12)
        ], className="mb-4"),

        # Generation controls
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H5("2. Generation Settings", className="mb-3"),
                        dbc.Row([
                            dbc.Col([
                                dbc.Label("Temperature:"),
                                dcc.Slider(
                                    id='temperature-slider',
                                    min=0.1,
                                    max=2.0,
                                    step=0.1,
                                    value=1.0,
                                    marks={0.1: '0.1', 0.5: '0.5', 1.0: '1.0', 1.5: '1.5', 2.0: '2.0'},
                                    tooltip={"placement": "bottom", "always_visible": True}
                                )
                            ], width=6),
                            dbc.Col([
                                dbc.Label("Max New Tokens:"),
                                dcc.Slider(
                                    id='max-tokens-slider',
                                    min=50,
                                    max=500,
                                    step=50,
                                    value=200,
                                    marks={50: '50', 150: '150', 250: '250', 350: '350', 500: '500'},
                                    tooltip={"placement": "bottom", "always_visible": True}
                                )
                            ], width=6)
                        ])
                    ])
                ])
            ], width=12)
        ], className="mb-4"),

        # Chat interface
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H5("3. Generate Text", className="mb-3"),
                        dbc.Label("Prompt:"),
                        dbc.Textarea(
                            id='prompt-input',
                            placeholder="Enter your prompt here...",
                            style={'height': '100px'},
                            className="mb-3"
                        ),
                        dbc.Button(
                            [html.I(className="bi bi-play-fill me-2"), "Generate"],
                            id='generate-btn',
                            color="success",
                            disabled=True
                        ),
                        html.Hr(className="my-4"),
                        html.H6("Generated Output:"),
                        html.Div(
                            id='generated-output',
                            style={
                                'backgroundColor': '#f8f9fa',
                                'padding': '20px',
                                'borderRadius': '5px',
                                'minHeight': '200px',
                                'whiteSpace': 'pre-wrap',
                                'fontFamily': 'monospace'
                            }
                        )
                    ])
                ])
            ], width=12)
        ])
    ], fluid=True)


@callback(
    [Output('model-status', 'children'),
     Output('generate-btn', 'disabled')],
    Input('load-model-btn', 'n_clicks'),
    State('checkpoint-selector', 'value'),
    prevent_initial_call=True
)
def load_model(n_clicks, checkpoint_path):
    """Load selected checkpoint into memory."""
    global loaded_model, loaded_config, loaded_checkpoint_path

    if not checkpoint_path:
        return dbc.Alert("Please select a checkpoint first", color="warning"), True

    try:
        checkpoint_path = Path(checkpoint_path)

        # Load config from run directory
        run_dir = checkpoint_path.parent.parent
        config_file = run_dir / 'config.json'

        if not config_file.exists():
            return dbc.Alert(f"Config not found: {config_file}", color="danger"), True

        with open(config_file) as f:
            config_dict = json.load(f)

        # Initialize model with config
        model_config = BDHConfig(
            vocab_size=256,
            n_embd=config_dict['model']['n_embd'],
            n_layer=config_dict['model']['n_layer'],
            n_head=config_dict['model']['n_head'],
            dropout=config_dict['model'].get('dropout', 0.1),
            mlp_internal_dim_multiplier=config_dict['model'].get('mlp_internal_dim_multiplier', 128),
            layer0_constraint_enabled=config_dict.get('layer0_constraint_enabled', False),
            layer0_strategy=config_dict.get('layer0_strategy', 'none')
        )

        model = BDH(model_config)

        # Load checkpoint weights
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()

        # Move to GPU if available
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        model = model.to(device)

        loaded_model = model
        loaded_config = config_dict
        loaded_checkpoint_path = checkpoint_path

        return dbc.Alert([
            html.H6("✓ Model Loaded Successfully", className="alert-heading"),
            html.P(f"Experiment: {config_dict['experiment']}", className="mb-1"),
            html.P(f"Architecture: {config_dict['model']['n_layer']} layers × {config_dict['model']['n_embd']}D × {config_dict['model']['n_head']} heads", className="mb-1"),
            html.P(f"Parameters: {config_dict['model']['n_params']:,}", className="mb-1"),
            html.P(f"Iteration: {checkpoint['iteration']:,}", className="mb-1"),
            html.P(f"Device: {device}", className="mb-0")
        ], color="success"), False

    except Exception as e:
        return dbc.Alert(f"Error loading model: {str(e)}", color="danger"), True


@callback(
    Output('generated-output', 'children'),
    Input('generate-btn', 'n_clicks'),
    [State('prompt-input', 'value'),
     State('temperature-slider', 'value'),
     State('max-tokens-slider', 'value')],
    prevent_initial_call=True
)
def generate_text(n_clicks, prompt, temperature, max_tokens):
    """Generate text from the loaded model."""
    global loaded_model, tokenizer

    if not loaded_model:
        return "No model loaded. Please load a checkpoint first."

    if not prompt:
        return "Please enter a prompt."

    try:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

        # Encode prompt
        prompt_tokens = tokenizer.encode(prompt)
        context = torch.tensor(prompt_tokens, dtype=torch.long).unsqueeze(0).to(device)

        # Generate
        with torch.no_grad():
            generated_tokens = loaded_model.generate(
                context,
                max_new_tokens=int(max_tokens),
                temperature=temperature
            )

        # Decode
        generated_text = tokenizer.decode(generated_tokens[0].tolist())

        return generated_text

    except Exception as e:
        return f"Error during generation: {str(e)}"
