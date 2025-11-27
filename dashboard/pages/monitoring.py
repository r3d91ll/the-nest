"""
Monitoring Page - Experiment Gallery

Discover and browse all training experiments.
"""

import dash
from dash import html, dcc, callback, Input, Output
import dash_bootstrap_components as dbc
from pathlib import Path
import json
from datetime import datetime
import subprocess
import re

dash.register_page(__name__, path='/monitoring', name='Monitoring', order=1)

# Find BDH experiments directory
BDH_ROOT = Path(__file__).parent.parent.parent  # dashboard/pages -> dashboard -> BDH root
EXPERIMENTS_DIR = BDH_ROOT / "experiments"
RUNS_REGISTRY_PATH = EXPERIMENTS_DIR / "runs_registry.json"


def load_configured_runs():
    """Load configured runs from registry (created but not yet launched)."""
    if RUNS_REGISTRY_PATH.exists():
        try:
            with open(RUNS_REGISTRY_PATH) as f:
                return json.load(f)
        except:
            return []
    return []


def get_running_experiments():
    """
    Detect which experiments are currently running and on which GPU.

    Uses two methods:
    1. Check for recently updated metrics.jsonl files (< 2 minutes old)
    2. Read GPU from the metrics file itself (more reliable than config.json)

    Returns:
        dict: {experiment_name: {'running': True, 'gpu': 'cuda:0', 'pid': None}}
    """
    running_exps = {}

    try:
        # Scan all experiments for recent metrics updates
        for exp_dir in EXPERIMENTS_DIR.iterdir():
            if not exp_dir.is_dir():
                continue
            if exp_dir.name.startswith('.') or exp_dir.name.startswith('_'):
                continue

            runs_dir = exp_dir / "runs"
            if not runs_dir.exists():
                continue

            # Check all runs for recent activity
            for run_dir in runs_dir.iterdir():
                if not run_dir.is_dir() or run_dir.name.startswith('.'):
                    continue

                # Check for any metrics file (single or multi-phase)
                metrics_files = [
                    run_dir / "metrics.jsonl",
                    run_dir / "phase1_metrics.jsonl",
                    run_dir / "phase2_metrics.jsonl",
                ]

                # Find the most recently updated metrics file
                import time
                most_recent_file = None
                most_recent_mtime = 0

                for mf in metrics_files:
                    if mf.exists():
                        mtime = mf.stat().st_mtime
                        if mtime > most_recent_mtime:
                            most_recent_mtime = mtime
                            most_recent_file = mf

                if not most_recent_file:
                    continue

                # Check if metrics file was updated in last 2 minutes
                age_seconds = time.time() - most_recent_mtime

                if age_seconds < 120:  # 2 minutes
                    # This experiment is running!
                    # Read GPU from latest metrics entry
                    gpu = 'Unknown'
                    try:
                        with open(most_recent_file, 'r') as f:
                            lines = f.readlines()
                            if lines:
                                # Parse last line to get GPU info
                                last_entry = json.loads(lines[-1])

                                # Auto-detect GPU from metrics (more reliable than config)
                                for gpu_idx in [0, 1, 2]:
                                    util_key = f'gpu{gpu_idx}_util'
                                    mem_key = f'gpu{gpu_idx}_mem_used'
                                    if util_key in last_entry and last_entry[util_key] and last_entry[util_key] > 50:
                                        gpu = f'cuda:{gpu_idx}'
                                        break
                                    elif mem_key in last_entry and last_entry[mem_key] and last_entry[mem_key] > 10000:
                                        gpu = f'cuda:{gpu_idx}'
                                        break
                    except:
                        pass

                    running_exps[exp_dir.name] = {
                        'running': True,
                        'gpu': gpu,
                        'pid': None,  # Not tracking PID with this method
                        'run': run_dir.name
                    }
                    break  # Only mark experiment once

    except Exception as e:
        # If detection fails, just return empty dict
        pass

    return running_exps


def discover_experiments():
    """
    Discover all experiments with runs, including configured runs from registry.

    Returns:
        List of dicts with experiment metadata
    """
    experiments = []

    if not EXPERIMENTS_DIR.exists():
        return experiments

    # Get running experiment status
    running_exps = get_running_experiments()

    # First, add configured runs from registry (only those not yet launched)
    configured_runs = load_configured_runs()
    for run in configured_runs:
        status = run.get('status', 'configured')
        # Only show runs that are still in "configured" state
        # "launched" runs will appear via folder discovery
        if status == 'configured':
            config = run.get('config', {})
            model = config.get('model', {})
            experiments.append({
                'name': run.get('name', 'Unknown'),
                'path': None,  # No folder yet
                'run_id': run.get('id'),
                'runs_count': 0,
                'latest_run': 'Not launched',
                'last_modified': datetime.fromisoformat(run.get('created', datetime.now().isoformat())),
                'config': config,
                'description': config.get('experiment', {}).get('hypothesis', ''),
                'running': False,
                'gpu': config.get('device'),
                'pid': None,
                'status': 'configured',  # Special status for configured but not launched
            })

    for exp_dir in EXPERIMENTS_DIR.iterdir():
        if not exp_dir.is_dir():
            continue
        if exp_dir.name.startswith('.') or exp_dir.name.startswith('_'):
            continue

        # Try to load README first (experiments with README but no runs are still valid)
        readme_file = exp_dir / "README.md"
        description = ""
        if readme_file.exists():
            try:
                lines = readme_file.read_text().split('\n')
                # Get first non-empty, non-header line
                for line in lines:
                    line = line.strip()
                    if line and not line.startswith('#'):
                        description = line[:200]  # First 200 chars
                        break
            except:
                pass

        # Check for runs directory
        runs_dir = exp_dir / "runs"
        if not runs_dir.exists():
            # Skip experiments with no runs directory AND no README
            if not readme_file.exists():
                continue
            # Has README but no runs directory - show it anyway
            runs = []
            latest_run = None
            config = {}
        else:
            # Count runs
            runs = [r for r in runs_dir.iterdir() if r.is_dir() and not r.name.startswith('.')]

            # Get latest run (if any)
            if runs:
                latest_run = max(runs, key=lambda r: r.stat().st_mtime)

                # Try to load config
                config_file = latest_run / "config.json"
                config = {}
                if config_file.exists():
                    try:
                        with open(config_file) as f:
                            config = json.load(f)
                    except:
                        pass
            else:
                # Has runs directory but no runs yet - show if README exists
                if not readme_file.exists():
                    continue
                latest_run = None
                config = {}

        # Check if this experiment is running
        running_info = running_exps.get(exp_dir.name, {})

        experiments.append({
            'name': exp_dir.name,
            'path': str(exp_dir),
            'runs_count': len(runs),
            'latest_run': latest_run.name if latest_run else 'No runs yet',
            'last_modified': datetime.fromtimestamp(latest_run.stat().st_mtime) if latest_run else datetime.fromtimestamp(exp_dir.stat().st_mtime),
            'config': config,
            'description': description,
            'running': running_info.get('running', False),
            'gpu': running_info.get('gpu'),
            'pid': running_info.get('pid')
        })

    # Sort by most recent
    experiments.sort(key=lambda e: e['last_modified'], reverse=True)

    return experiments


def check_run_status(run_path):
    """Check if a run has an error status."""
    if not run_path:
        return None
    status_file = Path(run_path) / "status.json"
    if status_file.exists():
        try:
            with open(status_file) as f:
                return json.load(f)
        except:
            pass
    # Also check config.json for error status
    config_file = Path(run_path) / "config.json"
    if config_file.exists():
        try:
            with open(config_file) as f:
                config = json.load(f)
                if config.get('status') == 'error':
                    return {
                        'status': 'error',
                        'error_type': config.get('error', 'Unknown error'),
                        'error_message': config.get('error', '')
                    }
        except:
            pass
    return None


def create_experiment_card(exp):
    """Create a card for an experiment"""

    # Get model info from config
    model_info = "Unknown architecture"
    if 'model' in exp['config']:
        m = exp['config']['model']
        n_layer = m.get('n_layer', '?')
        n_embd = m.get('n_embd', '?')
        n_head = m.get('n_head', '?')
        model_info = f"{n_layer} iterations × {n_embd}D × {n_head} heads"

    # Check if this is a configured (not launched) run
    is_configured = exp.get('status') == 'configured'

    # Check for error status in the latest run
    error_status = None
    if exp.get('path'):
        runs_dir = Path(exp['path']) / "runs"
        if runs_dir.exists():
            runs = sorted([r for r in runs_dir.iterdir() if r.is_dir()],
                         key=lambda r: r.stat().st_mtime, reverse=True)
            if runs:
                error_status = check_run_status(runs[0])

    # Status badges
    status_badges = []

    # Check for error first
    if error_status and error_status.get('status') == 'error':
        error_type = error_status.get('error_type', 'Error')
        status_badges.append(
            dbc.Badge([
                html.I(className="bi bi-exclamation-triangle-fill me-1"),
                "Error" if error_type != "OOM" else "OOM"
            ], color="danger", className="me-2")
        )
    elif is_configured:
        # Configured but not launched
        status_badges.append(
            dbc.Badge([
                html.I(className="bi bi-gear me-1"),
                "Ready to Launch"
            ], color="warning", className="me-2")
        )
        # GPU badge for target device
        gpu = exp.get('gpu', 'Unknown')
        if gpu:
            gpu_display = gpu.replace('cuda:', 'GPU ') if 'cuda' in str(gpu) else gpu
            status_badges.append(
                dbc.Badge([
                    html.I(className="bi bi-gpu-card me-1"),
                    gpu_display
                ], color="info", className="me-2")
            )
    elif exp.get('running', False):
        # Running badge
        status_badges.append(
            dbc.Badge([
                html.I(className="bi bi-play-fill me-1"),
                "Running"
            ], color="success", className="me-2")
        )
        # GPU badge
        gpu = exp.get('gpu', 'Unknown')
        gpu_display = gpu.replace('cuda:', 'GPU ') if 'cuda' in str(gpu) else gpu
        status_badges.append(
            dbc.Badge([
                html.I(className="bi bi-gpu-card me-1"),
                gpu_display
            ], color="primary", className="me-2")
        )
    else:
        status_badges.append(
            dbc.Badge([
                html.I(className="bi bi-stop-fill me-1"),
                "Stopped"
            ], color="secondary", className="me-2")
        )

    # Different footer for configured vs existing experiments
    if is_configured:
        footer_content = dbc.Button(
            [html.I(className="bi bi-eye me-2"), "View Config"],
            href=f"/experiment?run_id={exp.get('run_id')}",
            color="warning",
            size="sm"
        )
        runs_info = "Not launched yet"
    else:
        footer_content = dbc.Button(
            [html.I(className="bi bi-eye me-2"), "View Experiment"],
            href=f"/experiment?path={exp['path']}",
            color="primary",
            size="sm"
        )
        runs_info = f"{exp['runs_count']} run(s)"

    return dbc.Card([
        dbc.CardHeader([
            html.Div([
                html.H5(exp['name'], className="mb-0 d-inline-block me-3"),
                html.Div(status_badges, className="d-inline-block")
            ])
        ]),
        dbc.CardBody([
            html.P(exp['description'] or "No description available", className="text-muted small mb-2"),
            html.Hr(),
            html.Div([
                html.I(className="bi bi-cpu me-2"),
                html.Span(model_info, className="small"),
            ], className="mb-2"),
            html.Div([
                html.I(className="bi bi-folder me-2"),
                html.Span(runs_info, className="small me-3"),
                html.I(className="bi bi-clock me-2"),
                html.Span(exp['last_modified'].strftime("%Y-%m-%d %H:%M"), className="small"),
            ]),
        ]),
        dbc.CardFooter([footer_content])
    ], className="mb-3 shadow-sm")


# Layout
layout = html.Div([
    dbc.Row([
        dbc.Col([
            html.H1([
                html.I(className="bi bi-activity me-3"),
                "Training Monitoring"
            ]),
            html.P("Monitor all training experiments and runs", className="lead text-muted"),
        ], width=9),
        dbc.Col([
            dbc.Button([
                html.I(className="bi bi-arrow-clockwise me-2"),
                "Refresh"
            ], id="manual-refresh-btn", color="outline-secondary", size="sm", className="mt-2"),
        ], width=3, className="text-end"),
    ]),
    html.Hr(),

    dbc.Row([
        dbc.Col([
            html.Div(id='experiment-gallery')
        ])
    ]),

    # Auto-refresh every 15 seconds to catch status updates
    dcc.Interval(id='gallery-refresh', interval=15000, n_intervals=0)
])


@callback(
    Output('experiment-gallery', 'children'),
    Input('gallery-refresh', 'n_intervals'),
    Input('manual-refresh-btn', 'n_clicks'),
)
def update_gallery(n_intervals, n_clicks):
    """Update experiment gallery"""
    experiments = discover_experiments()

    if not experiments:
        return dbc.Alert([
            html.H4("No experiments found", className="alert-heading"),
            html.P(f"No experiment runs found in: {EXPERIMENTS_DIR}"),
            html.Hr(),
            html.P("Experiments should be in: experiments/EXPERIMENT_NAME/runs/TIMESTAMP/", className="mb-0")
        ], color="info")

    # Create cards in rows of 3
    cards = []
    for i in range(0, len(experiments), 3):
        row_exps = experiments[i:i+3]
        cards.append(
            dbc.Row([
                dbc.Col(create_experiment_card(exp), md=4)
                for exp in row_exps
            ], className="mb-3")
        )

    return html.Div([
        dbc.Alert([
            html.I(className="bi bi-info-circle me-2"),
            f"Found {len(experiments)} experiment(s)"
        ], color="light", className="mb-3"),
        html.Div(cards)
    ])
