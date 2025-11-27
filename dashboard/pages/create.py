"""
Create Training Page - Configure training runs

Mirrors the CONFIG structure from train.py scripts.
"""

import json
from datetime import datetime

import dash
from dash import html, dcc, callback, Input, Output, State
import dash_bootstrap_components as dbc

from dashboard.utils.registry import (
    load_training_datasets,
    load_runs_registry,
    save_runs_registry,
)
from dashboard.config_loader import get_dashboard_config

dash.register_page(__name__, path='/create', name='Create Training', order=4)


def get_dataset_options():
    """Get dropdown options for available training datasets."""
    datasets = load_training_datasets()
    return [
        {"label": f"{d['name']} ({d['tokenization']}, {d['size_mb']:.1f}MB)", "value": d['id']}
        for d in datasets
    ]


def get_training_gpu_options():
    """Get dropdown options for GPUs available for training (respects role assignments)."""
    config = get_dashboard_config()
    available_gpus = config.get_available_training_gpus()

    if not available_gpus:
        # Fallback if no GPUs configured or all are busy/inference
        return [{"label": "No training GPUs available", "value": "", "disabled": True}]

    return [
        {
            "label": f"{gpu.device_id} - {gpu.name} ({gpu.memory_gb:.0f}GB)",
            "value": gpu.device_id
        }
        for gpu in available_gpus
    ]

layout = dbc.Container([
    # Header
    html.H1([html.I(className="bi bi-plus-circle me-3"), "Create Training Run"], className="mb-2"),
    html.P("Configure all parameters for a new BDH training run.", className="text-muted mb-4"),

    # Single form card
    dbc.Card([
        dbc.CardBody([
            # =========================================================
            # EXPERIMENT SECTION
            # =========================================================
            html.H5([html.I(className="bi bi-tag me-2"), "Experiment"], className="text-primary mb-3"),
            dbc.Row([
                dbc.Col([
                    dbc.Label("Experiment Name", className="fw-bold"),
                    dbc.Input(id="experiment-name", placeholder="e.g., bdh_shakespeare_10m"),
                ], md=4),
                dbc.Col([
                    dbc.Label("Version", className="fw-bold"),
                    dbc.Input(id="experiment-version", value="1.0"),
                ], md=2),
                dbc.Col([
                    dbc.Label("Hypothesis", className="fw-bold"),
                    dbc.Input(id="experiment-hypothesis", placeholder="What are you testing?"),
                ], md=6),
            ], className="mb-4"),

            html.Hr(),

            # =========================================================
            # MODEL SECTION
            # =========================================================
            html.H5([html.I(className="bi bi-diagram-3 me-2"), "Model"], className="text-primary mb-3"),
            dbc.Row([
                dbc.Col([
                    dbc.Label("n_layer", className="fw-bold"),
                    dbc.Input(id="model-n-layer", type="number", value=6, min=1, max=24),
                    html.Small("Iterations through shared params", className="text-muted"),
                ], md=2),
                dbc.Col([
                    dbc.Label("n_embd", className="fw-bold"),
                    dbc.Input(id="model-n-embd", type="number", value=192, min=32, max=2048, step=32),
                    html.Small("Embedding dimension", className="text-muted"),
                ], md=2),
                dbc.Col([
                    dbc.Label("n_head", className="fw-bold"),
                    dbc.Input(id="model-n-head", type="number", value=4, min=1, max=32),
                    html.Small("Attention heads", className="text-muted"),
                ], md=2),
                dbc.Col([
                    dbc.Label("mlp_internal_dim_multiplier", className="fw-bold"),
                    dbc.Input(id="model-mlp-mult", type="number", value=96, min=16, max=512, step=16),
                    html.Small("MLP latent scale", className="text-muted"),
                ], md=2),
                dbc.Col([
                    dbc.Label("vocab_size", className="fw-bold"),
                    dbc.Input(id="model-vocab-size", type="number", value=256),
                    html.Small("256=byte, 32000=BPE", className="text-muted"),
                ], md=2),
                dbc.Col([
                    dbc.Label("dropout", className="fw-bold"),
                    dbc.Input(id="model-dropout", type="number", value=0.1, min=0, max=0.5, step=0.05),
                    html.Small("Dropout rate", className="text-muted"),
                ], md=2),
            ], className="mb-4"),

            html.Hr(),

            # =========================================================
            # TRAINING SECTION
            # =========================================================
            html.H5([html.I(className="bi bi-sliders me-2"), "Training"], className="text-primary mb-3"),
            dbc.Row([
                dbc.Col([
                    dbc.Label("block_size", className="fw-bold"),
                    dbc.Input(id="training-block-size", type="number", value=512, min=64, max=2048, step=64),
                    html.Small("Context length", className="text-muted"),
                ], md=2),
                dbc.Col([
                    dbc.Label("batch_size", className="fw-bold"),
                    dbc.Input(id="training-batch-size", type="number", value=32, min=1, max=256),
                    html.Small("Samples per step", className="text-muted"),
                ], md=2),
                dbc.Col([
                    dbc.Label("max_iters", className="fw-bold"),
                    dbc.Input(id="training-max-iters", type="number", value=3000, min=100, max=100000, step=100),
                    html.Small("Training iterations", className="text-muted"),
                ], md=2),
                dbc.Col([
                    dbc.Label("learning_rate", className="fw-bold"),
                    dbc.Input(id="training-lr", type="number", value=0.001, min=0.00001, max=0.1, step=0.0001),
                    html.Small("AdamW learning rate", className="text-muted"),
                ], md=2),
                dbc.Col([
                    dbc.Label("weight_decay", className="fw-bold"),
                    dbc.Input(id="training-weight-decay", type="number", value=0.1, min=0, max=1, step=0.01),
                    html.Small("L2 regularization", className="text-muted"),
                ], md=2),
            ], className="mb-4"),

            html.Hr(),

            # =========================================================
            # LOGGING SECTION
            # =========================================================
            html.H5([html.I(className="bi bi-journal-text me-2"), "Logging"], className="text-primary mb-3"),
            dbc.Row([
                dbc.Col([
                    dbc.Label("log_interval", className="fw-bold"),
                    dbc.Input(id="logging-log-interval", type="number", value=100, min=1),
                    html.Small("Steps between log outputs", className="text-muted"),
                ], md=2),
                dbc.Col([
                    dbc.Label("eval_interval", className="fw-bold"),
                    dbc.Input(id="logging-eval-interval", type="number", value=500, min=1),
                    html.Small("Steps between evaluations", className="text-muted"),
                ], md=2),
                dbc.Col([
                    dbc.Label("checkpoint_interval", className="fw-bold"),
                    dbc.Input(id="logging-checkpoint-interval", type="number", value=1000, min=100),
                    html.Small("Steps between checkpoints", className="text-muted"),
                ], md=2),
            ], className="mb-4"),

            html.Hr(),

            # =========================================================
            # DATA SECTION
            # =========================================================
            html.H5([html.I(className="bi bi-database me-2"), "Data"], className="text-primary mb-3"),
            dbc.Row([
                dbc.Col([
                    dbc.Label("Training Dataset", className="fw-bold"),
                    dcc.Dropdown(id="data-dataset", options=get_dataset_options(), placeholder="Select a training dataset..."),
                    html.Small("From Datasets registry", className="text-muted"),
                ], md=6),
                dbc.Col([
                    dbc.Label("train_split", className="fw-bold"),
                    dbc.Input(id="data-train-split", type="number", value=0.9, min=0.5, max=0.99, step=0.05),
                    html.Small("Fraction for training", className="text-muted"),
                ], md=2),
            ], className="mb-4"),

            html.Hr(),

            # =========================================================
            # TOKENIZER SECTION
            # =========================================================
            html.H5([html.I(className="bi bi-type me-2"), "Tokenizer"], className="text-primary mb-3"),
            dbc.Row([
                dbc.Col([
                    dbc.Label("Tokenization Method", className="fw-bold"),
                    dbc.RadioItems(
                        id="tokenizer-method",
                        options=[
                            {"label": "Byte-level (vocab=256)", "value": "byte"},
                            {"label": "BPE (vocab=32000)", "value": "bpe"},
                        ],
                        value="byte",
                        inline=True,
                    ),
                ], md=6),
            ], className="mb-4"),

            html.Hr(),

            # =========================================================
            # DEVICE SECTION
            # =========================================================
            html.H5([html.I(className="bi bi-gpu-card me-2"), "Device"], className="text-primary mb-3"),
            dbc.Row([
                dbc.Col([
                    dbc.Label("Training GPU", className="fw-bold"),
                    dcc.Dropdown(
                        id="device-gpu",
                        options=get_training_gpu_options(),
                        placeholder="Select a training GPU...",
                    ),
                    html.Small(
                        "Only GPUs with role=training and assignment=open are shown. "
                        "Configure GPU roles in the Config page.",
                        className="text-muted"
                    ),
                ], md=3),
            ], className="mb-4"),

            # =========================================================
            # SUBMIT BUTTON
            # =========================================================
            html.Hr(),
            dbc.Row([
                dbc.Col([
                    dbc.Button([
                        html.I(className="bi bi-save me-2"),
                        "Create Training Run"
                    ], id="create-run-btn", color="primary", size="lg", className="w-100"),
                ], md=4, className="offset-md-4"),
            ]),

            # Output area
            html.Div(id="training-run-output", className="mt-4"),

        ])
    ]),

], fluid=True, className="py-4")


# =============================================================================
# Callbacks
# =============================================================================

@callback(
    Output("training-run-output", "children"),
    Input("create-run-btn", "n_clicks"),
    State("experiment-name", "value"),
    State("experiment-version", "value"),
    State("experiment-hypothesis", "value"),
    State("model-n-layer", "value"),
    State("model-n-embd", "value"),
    State("model-n-head", "value"),
    State("model-mlp-mult", "value"),
    State("model-vocab-size", "value"),
    State("model-dropout", "value"),
    State("training-block-size", "value"),
    State("training-batch-size", "value"),
    State("training-max-iters", "value"),
    State("training-lr", "value"),
    State("training-weight-decay", "value"),
    State("logging-log-interval", "value"),
    State("logging-eval-interval", "value"),
    State("logging-checkpoint-interval", "value"),
    State("data-dataset", "value"),
    State("data-train-split", "value"),
    State("tokenizer-method", "value"),
    State("device-gpu", "value"),
    prevent_initial_call=True,
)
def create_training_run(
    _n_clicks,  # Required by Dash but unused
    exp_name, exp_version, exp_hypothesis,
    n_layer, n_embd, n_head, mlp_mult, vocab_size, dropout,
    block_size, batch_size, max_iters, lr, weight_decay,
    log_interval, eval_interval, checkpoint_interval,
    dataset_id, train_split,
    tokenizer_method, device
):
    """Create a new training run configuration."""
    if not exp_name:
        return dbc.Alert("Please provide an experiment name.", color="warning")

    if not dataset_id:
        return dbc.Alert("Please select a training dataset.", color="warning")

    if not tokenizer_method:
        return dbc.Alert("Please select a tokenizer method.", color="warning")

    if not device:
        return dbc.Alert("Please select a GPU device.", color="warning")

    # Load dataset info
    datasets = load_training_datasets()
    dataset = next((d for d in datasets if d['id'] == dataset_id), None)
    if not dataset:
        return dbc.Alert("Selected dataset not found.", color="danger")

    # Generate run ID (include microseconds to prevent collision)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:21]  # Truncate microseconds
    run_id = f"{exp_name}_{timestamp}"

    # Build CONFIG structure
    config = {
        "experiment": {
            "name": exp_name,
            "version": exp_version or "1.0",
            "hypothesis": exp_hypothesis or "",
        },
        "model": {
            "n_layer": int(n_layer) if n_layer is not None else 6,
            "n_embd": int(n_embd) if n_embd is not None else 192,
            "n_head": int(n_head) if n_head is not None else 4,
            "mlp_internal_dim_multiplier": int(mlp_mult) if mlp_mult is not None else 96,
            "vocab_size": int(vocab_size) if vocab_size is not None else 256,
            "dropout": float(dropout) if dropout is not None else 0.1,
        },
        "training": {
            "block_size": int(block_size) if block_size is not None else 512,
            "batch_size": int(batch_size) if batch_size is not None else 32,
            "max_iters": int(max_iters) if max_iters is not None else 3000,
            "learning_rate": float(lr) if lr is not None else 0.001,
            "weight_decay": float(weight_decay) if weight_decay is not None else 0.1,
        },
        "logging": {
            "log_interval": int(log_interval) if log_interval is not None else 100,
            "eval_interval": int(eval_interval) if eval_interval is not None else 500,
            "checkpoint_interval": int(checkpoint_interval) if checkpoint_interval is not None else 1000,
        },
        "data": {
            "dataset_id": dataset_id,
            "dataset_name": dataset['name'],
            "dataset_path": dataset['path'],
            "train_split": float(train_split) if train_split is not None else 0.9,
        },
        "tokenizer": {
            "method": tokenizer_method,
            "vocab_size": 256 if tokenizer_method == "byte" else 32000,
        },
        "device": device,
    }

    # Create run entry
    run_entry = {
        "id": run_id,
        "name": exp_name,
        "config": config,
        "status": "configured",
        "created": datetime.now().isoformat(),
    }

    # Save to registry
    runs = load_runs_registry()
    runs.append(run_entry)
    save_runs_registry(runs)

    return dbc.Alert([
        html.I(className="bi bi-check-circle me-2"),
        f"Training run '{run_id}' created successfully! ",
        html.A("Go to Monitoring", href="/monitoring", className="alert-link"),
    ], color="success")
