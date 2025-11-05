"""
Grokking Tab - Launch Grokking Training from Checkpoints

UI for:
1. Browse experiments and select checkpoint
2. Configure grokking thresholds
3. Launch grokking training
4. Monitor active grokking runs
"""

from pathlib import Path
from typing import Dict, List, Optional
import json
import subprocess
from datetime import datetime

import dash
from dash import html, callback, Input, Output, State, dcc, ALL
import dash_bootstrap_components as dbc

# Register this page
dash.register_page(__name__, path='/grokking', title='Grokking Training')

# Paths
BDH_ROOT = Path(__file__).parent.parent.parent.parent.parent
EXPERIMENTS_DIR = BDH_ROOT / "experiments"


def scan_experiments_with_runs() -> List[Dict]:
    """
    Scan experiments directory and return only experiments with completed runs.

    Returns list of dicts with:
    - name: experiment name
    - runs: list of run directories
    """
    experiments = []

    if not EXPERIMENTS_DIR.exists():
        return experiments

    for exp_dir in sorted(EXPERIMENTS_DIR.iterdir()):
        if not exp_dir.is_dir() or exp_dir.name.startswith('.'):
            continue

        runs_dir = exp_dir / "runs"
        if not runs_dir.exists():
            continue

        runs = []
        for run_dir in sorted(runs_dir.iterdir(), reverse=True):
            if run_dir.is_dir() and not run_dir.name.startswith('grokking_'):
                # Check if has checkpoints
                checkpoints_dir = run_dir / "checkpoints"
                if checkpoints_dir.exists():
                    # Count checkpoints
                    ckpts = list(checkpoints_dir.glob("checkpoint_iter_*.pt"))
                    if ckpts:
                        runs.append({
                            'name': run_dir.name,
                            'path': run_dir,
                            'checkpoint_count': len(ckpts)
                        })

        if runs:
            experiments.append({
                'name': exp_dir.name,
                'path': exp_dir,
                'runs': runs
            })

    return experiments


def get_checkpoints_for_run(run_path: Path) -> List[Dict]:
    """
    Get all checkpoints for a run.

    Returns list of dicts with:
    - name: checkpoint filename
    - path: full path
    - iteration: iteration number
    """
    checkpoints = []
    checkpoints_dir = run_path / "checkpoints"

    if not checkpoints_dir.exists():
        return checkpoints

    for ckpt_file in checkpoints_dir.glob("checkpoint_iter_*.pt"):
        try:
            # Extract iteration number from filename
            iter_num = int(ckpt_file.stem.split('_')[-1])
            checkpoints.append({
                'name': ckpt_file.name,
                'path': ckpt_file,
                'iteration': iter_num
            })
        except (ValueError, IndexError):
            continue

    # Sort by iteration (descending)
    checkpoints.sort(key=lambda x: x['iteration'], reverse=True)

    return checkpoints


def scan_active_grokking_runs() -> List[Dict]:
    """
    Scan for active grokking runs across all experiments.

    Returns list of dicts with:
    - name: grokking run name
    - experiment: parent experiment
    - status: RUNNING or COMPLETED
    - grokking_score: current score (if available)
    - iteration: current iteration
    """
    grokking_runs = []

    if not EXPERIMENTS_DIR.exists():
        return grokking_runs

    for exp_dir in EXPERIMENTS_DIR.iterdir():
        if not exp_dir.is_dir():
            continue

        runs_dir = exp_dir / "runs"
        if not runs_dir.exists():
            continue

        for run_dir in runs_dir.iterdir():
            if not run_dir.is_dir() or not run_dir.name.startswith('grokking_'):
                continue

            # This is a grokking run
            config_path = run_dir / "config.json"
            metrics_path = run_dir / "metrics.jsonl"

            if not config_path.exists():
                continue

            # Load config
            with open(config_path, 'r') as f:
                config = json.load(f)

            # Check status
            status = "DESIGN_ONLY"
            iteration = None
            grokking_score = None

            if metrics_path.exists():
                import time
                mtime = metrics_path.stat().st_mtime
                age_seconds = time.time() - mtime

                if age_seconds < 300:  # Active within last 5 minutes
                    status = "RUNNING"
                else:
                    status = "COMPLETED"

                # Get latest metrics
                try:
                    with open(metrics_path, 'r') as f:
                        lines = f.readlines()
                        if lines:
                            last_line = json.loads(lines[-1].strip())
                            iteration = last_line.get('iteration')
                            grokking_score = last_line.get('grokking_score')
                except:
                    pass

            grokking_runs.append({
                'name': run_dir.name,
                'experiment': exp_dir.name,
                'path': run_dir,
                'status': status,
                'iteration': iteration,
                'grokking_score': grokking_score,
                'parent_checkpoint': config.get('parent_checkpoint', 'unknown'),
                'stop_score': config.get('grokking_config', {}).get('stop_score', 3)
            })

    # Sort by modification time (most recent first)
    grokking_runs.sort(key=lambda x: x['path'].stat().st_mtime, reverse=True)

    return grokking_runs


# Layout
layout = html.Div([
    dbc.Container([
        html.H1("🎯 Grokking Training", className="mb-4 mt-4"),

        dbc.Alert([
            html.H5("What is Grokking Training?", className="alert-heading"),
            html.P([
                "Grokking is a phase transition from memorization to generalization. ",
                "After reaching convergence (~95%), continued training can induce grokking - ",
                "where the model suddenly 'understands' the underlying patterns and ",
                "validation loss collapses to match training loss."
            ]),
            html.P([
                "This tab lets you select a converged checkpoint and automatically train ",
                "it until grokking is detected (≥3/5 criteria met)."
            ], className="mb-0")
        ], color="info", className="mb-4"),

        # Step 1: Select Experiment
        html.H3("Step 1: Select Experiment", className="mb-3"),
        dbc.Card([
            dbc.CardBody([
                dbc.Row([
                    dbc.Col([
                        dbc.Label("Experiment"),
                        dcc.Dropdown(
                            id='grokking-experiment-dropdown',
                            placeholder="Select an experiment...",
                            style={'width': '100%'}
                        )
                    ], width=12)
                ])
            ])
        ], className="mb-4"),

        # Step 2: Select Run
        html.H3("Step 2: Select Run", className="mb-3"),
        dbc.Card([
            dbc.CardBody([
                dbc.Row([
                    dbc.Col([
                        dbc.Label("Run (converged training session)"),
                        dcc.Dropdown(
                            id='grokking-run-dropdown',
                            placeholder="First select an experiment...",
                            style={'width': '100%'}
                        )
                    ], width=12)
                ])
            ])
        ], className="mb-4"),

        # Step 3: Select Checkpoint
        html.H3("Step 3: Select Checkpoint", className="mb-3"),
        dbc.Card([
            dbc.CardBody([
                dbc.Row([
                    dbc.Col([
                        dbc.Label("Checkpoint (model snapshot)"),
                        dcc.Dropdown(
                            id='grokking-checkpoint-dropdown',
                            placeholder="First select a run...",
                            style={'width': '100%'}
                        )
                    ], width=12)
                ])
            ])
        ], className="mb-4"),

        # Step 4: Configure Thresholds
        html.H3("Step 4: Configure Grokking Thresholds", className="mb-3"),
        dbc.Card([
            dbc.CardBody([
                dbc.Row([
                    dbc.Col([
                        dbc.Label("Gap Threshold (generalization gap collapse)"),
                        dbc.Input(id='gap-threshold', type='number', value=0.05, step=0.01, min=0.01, max=0.5),
                        dbc.FormText("Target: val_loss - train_loss < threshold (default: 0.05)")
                    ], width=6),
                    dbc.Col([
                        dbc.Label("Drop Threshold (plateau → sudden drop)"),
                        dbc.Input(id='drop-threshold', type='number', value=0.30, step=0.05, min=0.1, max=0.9),
                        dbc.FormText("Minimum drop percentage after plateau (default: 0.30 = 30%)")
                    ], width=6)
                ], className="mb-3"),
                dbc.Row([
                    dbc.Col([
                        dbc.Label("Stability CV (coefficient of variation)"),
                        dbc.Input(id='stability-cv', type='number', value=0.02, step=0.01, min=0.001, max=0.1),
                        dbc.FormText("Max CV for statistical stability (default: 0.02)")
                    ], width=6),
                    dbc.Col([
                        dbc.Label("Stop Score (criteria to meet)"),
                        dbc.Input(id='stop-score', type='number', value=3, step=1, min=1, max=5),
                        dbc.FormText("Stop when this many criteria met (default: 3/5)")
                    ], width=6)
                ], className="mb-3"),
                dbc.Row([
                    dbc.Col([
                        dbc.Label("Max Iterations"),
                        dbc.Input(id='max-iters', type='number', value=100000, step=10000, min=10000, max=1000000),
                        dbc.FormText("Maximum training iterations (default: 100,000)")
                    ], width=6),
                    dbc.Col([
                        dbc.Label("Device"),
                        dcc.Dropdown(
                            id='device-dropdown',
                            options=[
                                {'label': 'GPU 0 (cuda:0)', 'value': 'cuda:0'},
                                {'label': 'GPU 1 (cuda:1)', 'value': 'cuda:1'},
                                {'label': 'CPU', 'value': 'cpu'}
                            ],
                            value='cuda:0',
                            style={'width': '100%'}
                        ),
                        dbc.FormText("Training device (default: cuda:0)")
                    ], width=6)
                ])
            ])
        ], className="mb-4"),

        # Launch Button
        dbc.Row([
            dbc.Col([
                dbc.Button(
                    "🚀 Start Grokking Training",
                    id='start-grokking-button',
                    color='success',
                    size='lg',
                    className='w-100',
                    disabled=True
                )
            ], width=12)
        ], className="mb-4"),

        # Status message
        html.Div(id='grokking-launch-status'),

        html.Hr(),

        # Active Grokking Runs
        html.H3("Active Grokking Runs", className="mb-3 mt-4"),
        html.Div(id='active-grokking-runs'),

        # Auto-refresh for active runs
        dcc.Interval(id='grokking-refresh-interval', interval=5000, n_intervals=0)

    ], fluid=True, className="px-4")
])


# Callbacks

@callback(
    Output('grokking-experiment-dropdown', 'options'),
    Input('grokking-refresh-interval', 'n_intervals')
)
def update_experiment_dropdown(n):
    """Populate experiment dropdown with experiments that have runs."""
    experiments = scan_experiments_with_runs()
    return [
        {'label': f"{exp['name']} ({len(exp['runs'])} runs)", 'value': exp['name']}
        for exp in experiments
    ]


@callback(
    Output('grokking-run-dropdown', 'options'),
    Output('grokking-run-dropdown', 'disabled'),
    Input('grokking-experiment-dropdown', 'value')
)
def update_run_dropdown(experiment_name):
    """Populate run dropdown when experiment is selected."""
    if not experiment_name:
        return [], True

    experiments = scan_experiments_with_runs()
    selected_exp = next((e for e in experiments if e['name'] == experiment_name), None)

    if not selected_exp:
        return [], True

    options = [
        {
            'label': f"{run['name']} ({run['checkpoint_count']} checkpoints)",
            'value': run['name']
        }
        for run in selected_exp['runs']
    ]

    return options, False


@callback(
    Output('grokking-checkpoint-dropdown', 'options'),
    Output('grokking-checkpoint-dropdown', 'disabled'),
    Output('start-grokking-button', 'disabled'),
    Input('grokking-run-dropdown', 'value'),
    State('grokking-experiment-dropdown', 'value')
)
def update_checkpoint_dropdown(run_name, experiment_name):
    """Populate checkpoint dropdown when run is selected."""
    if not run_name or not experiment_name:
        return [], True, True

    run_path = EXPERIMENTS_DIR / experiment_name / "runs" / run_name
    checkpoints = get_checkpoints_for_run(run_path)

    if not checkpoints:
        return [], True, True

    options = [
        {
            'label': f"{ckpt['name']} (iteration {ckpt['iteration']:,})",
            'value': ckpt['name']
        }
        for ckpt in checkpoints
    ]

    return options, False, False


@callback(
    Output('grokking-launch-status', 'children'),
    Input('start-grokking-button', 'n_clicks'),
    State('grokking-experiment-dropdown', 'value'),
    State('grokking-run-dropdown', 'value'),
    State('grokking-checkpoint-dropdown', 'value'),
    State('gap-threshold', 'value'),
    State('drop-threshold', 'value'),
    State('stability-cv', 'value'),
    State('stop-score', 'value'),
    State('max-iters', 'value'),
    State('device-dropdown', 'value'),
    prevent_initial_call=True
)
def launch_grokking_training(n_clicks, experiment, run, checkpoint, gap, drop, cv, score, max_iters, device):
    """Launch grokking training in background process."""
    if not all([experiment, run, checkpoint]):
        return dbc.Alert("Please select experiment, run, and checkpoint.", color="warning")

    # Construct paths
    checkpoint_path = EXPERIMENTS_DIR / experiment / "runs" / run / "checkpoints" / checkpoint
    config_path = EXPERIMENTS_DIR / experiment / "runs" / run / "config.json"

    if not checkpoint_path.exists() or not config_path.exists():
        return dbc.Alert("Checkpoint or config file not found.", color="danger")

    # Create grokking run directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    ckpt_base = checkpoint.replace('.pt', '').replace('checkpoint_', '')
    grokking_run_name = f"grokking_from_{ckpt_base}_{timestamp}"
    grokking_run_dir = EXPERIMENTS_DIR / experiment / "runs" / grokking_run_name

    try:
        grokking_run_dir.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        return dbc.Alert(f"Failed to create output directory: {e}", color="danger")

    # TODO: Launch training script
    # For now, just create a placeholder
    # In production, this would launch the grokking trainer

    # Create placeholder config
    grokking_config = {
        'experiment': experiment,
        'parent_run': run,
        'parent_checkpoint': checkpoint,
        'grokking': True,
        'grokking_config': {
            'gap_threshold': gap,
            'drop_threshold': drop,
            'stability_threshold': cv,
            'stop_score': score,
            'max_iters': max_iters,
            'device': device
        },
        'status': 'QUEUED'
    }

    config_file = grokking_run_dir / "config.json"
    with open(config_file, 'w') as f:
        json.dump(grokking_config, f, indent=2)

    return dbc.Alert([
        html.H5("✓ Grokking Training Queued", className="alert-heading"),
        html.P(f"Run name: {grokking_run_name}"),
        html.P(f"Output directory: {grokking_run_dir}"),
        html.Hr(),
        html.P([
            "⚠️ ", html.Strong("Manual launch required:"), " The grokking trainer requires dataset loading. ",
            "Navigate to the output directory and run the training script manually with your dataset."
        ], className="mb-0"),
        html.Pre(f"cd {grokking_run_dir}\n# Load dataset and call GrokkingTrainer.train(dataset)",
                 style={'backgroundColor': '#f5f5f5', 'padding': '10px', 'borderRadius': '5px'})
    ], color="success")


@callback(
    Output('active-grokking-runs', 'children'),
    Input('grokking-refresh-interval', 'n_intervals')
)
def update_active_runs(n):
    """Display active grokking runs."""
    grokking_runs = scan_active_grokking_runs()

    if not grokking_runs:
        return dbc.Alert("No grokking runs found.", color="info")

    run_cards = []
    for run in grokking_runs:
        # Status badge
        if run['status'] == 'RUNNING':
            badge_color = 'success'
            status_icon = '▶'
        elif run['status'] == 'COMPLETED':
            badge_color = 'secondary'
            status_icon = '✓'
        else:
            badge_color = 'warning'
            status_icon = '○'

        # Grokking score progress
        score = run.get('grokking_score')
        stop_score = run.get('stop_score', 3)

        if score is not None:
            score_text = f"{score}/{stop_score} criteria met"
            score_pct = (score / stop_score) * 100
        else:
            score_text = "No data yet"
            score_pct = 0

        run_card = dbc.Card([
            dbc.CardBody([
                html.H5([
                    f"{status_icon} {run['name']}",
                    dbc.Badge(run['status'], color=badge_color, className="ms-2")
                ]),
                html.P([
                    html.Strong("Experiment: "), run['experiment'], html.Br(),
                    html.Strong("From checkpoint: "), run['parent_checkpoint'], html.Br(),
                    html.Strong("Iteration: "), f"{run['iteration']:,}" if run['iteration'] else "N/A", html.Br(),
                    html.Strong("Grokking Score: "), score_text
                ], className="mb-2"),
                dbc.Progress(value=score_pct, label=score_text, className="mb-3"),
                dbc.ButtonGroup([
                    dbc.Button("📊 View Metrics",
                              href=f"/experiment/{run['experiment']}?run={run['name']}",
                              color="primary", size="sm"),
                    dbc.Button("📁 Open Folder", color="secondary", size="sm",
                              id={'type': 'open-folder', 'index': run['name']})
                ])
            ])
        ], className="mb-3")

        run_cards.append(run_card)

    return html.Div(run_cards)
