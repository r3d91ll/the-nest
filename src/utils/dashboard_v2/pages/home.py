"""
Home Page - Experiment Gallery

Discover and browse all BDH experiments.
"""

import dash
from dash import html, dcc, callback, Input, Output
import dash_bootstrap_components as dbc
from pathlib import Path
import json
from datetime import datetime
import subprocess
import re

dash.register_page(__name__, path='/', name='Home')

# Find BDH experiments directory
BDH_ROOT = Path(__file__).parent.parent.parent.parent.parent
EXPERIMENTS_DIR = BDH_ROOT / "experiments"


def get_running_experiments():
    """
    Detect which experiments are currently running and on which GPU.

    Uses screen session names (train_* pattern) to identify running experiments.

    Returns:
        dict: {experiment_name: {'running': True, 'gpu': 'cuda:0', 'pid': 12345}}
    """
    running_exps = {}

    try:
        # Get screen sessions
        result = subprocess.run(
            ['screen', '-ls'],
            capture_output=True,
            text=True,
            timeout=2
        )

        for line in result.stdout.split('\n'):
            # Look for patterns like: 742931.train_phil_poc
            if 'train_' in line and ('Detached' in line or 'Attached' in line):
                # Extract screen name
                parts = line.strip().split()
                if parts:
                    screen_full = parts[0]  # e.g., "742931.train_phil_poc"
                    if '.' in screen_full:
                        pid, screen_name = screen_full.split('.', 1)

                        # Map screen name to experiment name
                        # train_phil_poc -> BDH_Philosophy_Conversational_POC
                        # train_phil_poc_v2 -> BDH_Philosophy_Conversational_POC_v2
                        exp_name = None

                        # Try to match screen name to experiment directories
                        screen_base = screen_name.replace('train_', '')  # phil_poc or phil_poc_v2

                        # Collect all matches and pick the best one
                        matches = []
                        for exp_dir in EXPERIMENTS_DIR.iterdir():
                            if not exp_dir.is_dir():
                                continue

                            exp_lower = exp_dir.name.lower()
                            screen_parts = screen_base.split('_')

                            # Check if all screen parts appear in experiment name
                            all_parts_match = True
                            for part in screen_parts:
                                if part not in exp_lower:
                                    all_parts_match = False
                                    break

                            if all_parts_match:
                                # Calculate match quality (more matching parts = better)
                                matches.append((exp_dir.name, len(screen_parts)))

                        # Pick the best match (most matching parts, and prefer exact v2 suffix match)
                        if matches:
                            # Sort by: 1) v2 suffix match, 2) number of parts matched
                            has_v2 = 'v2' in screen_base
                            matches.sort(key=lambda m: (
                                m[0].endswith('_v2') == has_v2,  # Prefer matching v2 suffix
                                m[1]  # Then by number of parts
                            ), reverse=True)
                            exp_name = matches[0][0]

                        if exp_name:
                            # Try to find GPU from config.json in latest run
                            exp_path = EXPERIMENTS_DIR / exp_name / "runs"
                            gpu = None
                            if exp_path.exists():
                                runs = sorted([r for r in exp_path.iterdir() if r.is_dir() and not r.name.startswith('.')],
                                             key=lambda r: r.stat().st_mtime, reverse=True)
                                if runs:
                                    config_file = runs[0] / "config.json"
                                    if config_file.exists():
                                        try:
                                            with open(config_file) as f:
                                                config = json.load(f)
                                                gpu = config.get('device', 'Unknown')
                                        except:
                                            pass

                            running_exps[exp_name] = {
                                'running': True,
                                'gpu': gpu or 'Unknown',
                                'pid': pid
                            }
    except Exception as e:
        # If detection fails, just return empty dict
        pass

    return running_exps


def discover_experiments():
    """
    Discover all experiments with runs.

    Returns:
        List of dicts with experiment metadata
    """
    experiments = []

    if not EXPERIMENTS_DIR.exists():
        return experiments

    # Get running experiment status
    running_exps = get_running_experiments()

    for exp_dir in EXPERIMENTS_DIR.iterdir():
        if not exp_dir.is_dir():
            continue
        if exp_dir.name.startswith('.') or exp_dir.name.startswith('_'):
            continue

        # Check for runs directory
        runs_dir = exp_dir / "runs"
        if not runs_dir.exists():
            continue

        # Count runs
        runs = [r for r in runs_dir.iterdir() if r.is_dir() and not r.name.startswith('.')]
        if not runs:
            continue

        # Get latest run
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

        # Try to load README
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

        # Check if this experiment is running
        running_info = running_exps.get(exp_dir.name, {})

        experiments.append({
            'name': exp_dir.name,
            'path': str(exp_dir),
            'runs_count': len(runs),
            'latest_run': latest_run.name,
            'last_modified': datetime.fromtimestamp(latest_run.stat().st_mtime),
            'config': config,
            'description': description,
            'running': running_info.get('running', False),
            'gpu': running_info.get('gpu'),
            'pid': running_info.get('pid')
        })

    # Sort by most recent
    experiments.sort(key=lambda e: e['last_modified'], reverse=True)

    return experiments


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

    # Status badges
    status_badges = []
    if exp.get('running', False):
        # Running badge
        status_badges.append(
            dbc.Badge([
                html.I(className="bi bi-play-fill me-1"),
                "Running"
            ], color="success", className="me-2")
        )

        # GPU badge
        gpu = exp.get('gpu', 'Unknown')
        gpu_display = gpu.replace('cuda:', 'GPU').upper() if 'cuda' in gpu else gpu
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
                html.Span(f"{exp['runs_count']} run(s)", className="small me-3"),
                html.I(className="bi bi-clock me-2"),
                html.Span(exp['last_modified'].strftime("%Y-%m-%d %H:%M"), className="small"),
            ]),
        ]),
        dbc.CardFooter([
            dbc.Button(
                [html.I(className="bi bi-eye me-2"), "View Experiment"],
                href=f"/experiment?path={exp['path']}",
                color="primary",
                size="sm"
            )
        ])
    ], className="mb-3 shadow-sm")


# Layout
layout = html.Div([
    dbc.Row([
        dbc.Col([
            html.H1([
                html.I(className="bi bi-grid-3x3-gap me-3"),
                "Experiment Gallery"
            ]),
            html.P("Browse all BDH training experiments", className="lead text-muted"),
            html.Hr(),
        ])
    ]),

    dbc.Row([
        dbc.Col([
            html.Div(id='experiment-gallery')
        ])
    ]),

    # Auto-refresh every 30 seconds
    dcc.Interval(id='gallery-refresh', interval=30000, n_intervals=0)
])


@callback(
    Output('experiment-gallery', 'children'),
    Input('gallery-refresh', 'n_intervals')
)
def update_gallery(n):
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
