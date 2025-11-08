"""
Home Page - Experiment Gallery

Grid-based gallery showing all experiments with status indicators.
"""

from pathlib import Path
from typing import Dict, List, Tuple
import json

import dash
from dash import html, callback, Input, Output, dcc
import dash_bootstrap_components as dbc

# Register this as the home page
dash.register_page(__name__, path='/', title='BDH Experiments')

# Paths
BDH_ROOT = Path(__file__).parent.parent.parent.parent.parent
EXPERIMENTS_DIR = BDH_ROOT / "experiments"


def scan_experiments() -> List[Dict]:
    """
    Scan experiments directory and return experiment metadata.

    Returns list of dicts with:
    - name: experiment name
    - path: path to experiment root
    - status: RUNNING, COMPLETED, DESIGN_ONLY
    - runs: list of run directories
    - latest_run: most recent run directory
    - iteration: current iteration (if running)
    - has_readme: boolean
    """
    experiments = []

    if not EXPERIMENTS_DIR.exists():
        return experiments

    for exp_dir in sorted(EXPERIMENTS_DIR.iterdir()):
        if not exp_dir.is_dir() or exp_dir.name.startswith('.'):
            continue

        readme_path = exp_dir / "EXPERIMENT_NOTES.md"
        has_readme = readme_path.exists()

        runs_dir = exp_dir / "runs"
        runs = []
        latest_run = None
        status = "DESIGN_ONLY"

        if runs_dir.exists():
            for run_dir in sorted(runs_dir.iterdir(), reverse=True):
                if run_dir.is_dir():
                    runs.append(run_dir.name)
                    if latest_run is None:
                        latest_run = run_dir

            if runs:
                status = "COMPLETED"

                # Check if latest run is active
                if latest_run:
                    metrics_file = latest_run / "metrics.jsonl"
                    if metrics_file.exists():
                        # Check if recently updated (within last 5 minutes)
                        import time
                        mtime = metrics_file.stat().st_mtime
                        age_seconds = time.time() - mtime
                        if age_seconds < 300:  # 5 minutes
                            status = "RUNNING"

        # Get iteration count from latest run
        iteration = None
        if latest_run:
            metrics_file = latest_run / "metrics.jsonl"
            if metrics_file.exists():
                try:
                    with open(metrics_file, 'r') as f:
                        lines = f.readlines()
                        if lines:
                            last_line = json.loads(lines[-1].strip())
                            iteration = last_line.get('iteration')
                except:
                    pass

        experiments.append({
            'name': exp_dir.name,
            'path': exp_dir,
            'status': status,
            'runs': runs,
            'latest_run': latest_run,
            'iteration': iteration,
            'has_readme': has_readme,
            'run_count': len(runs)
        })

    return experiments


def create_experiment_card(exp: Dict) -> dbc.Card:
    """Create a card for a single experiment."""

    # Status badge
    status_colors = {
        'RUNNING': 'success',
        'COMPLETED': 'secondary',
        'DESIGN_ONLY': 'info'
    }
    status_icons = {
        'RUNNING': 'bi-play-circle-fill',
        'COMPLETED': 'bi-check-circle-fill',
        'DESIGN_ONLY': 'bi-file-text'
    }

    status_badge = dbc.Badge(
        [
            html.I(className=f"bi {status_icons[exp['status']]} me-1"),
            exp['status'].replace('_', ' ')
        ],
        color=status_colors[exp['status']],
        className="mb-2"
    )

    # Iteration info
    iter_info = None
    if exp['iteration'] is not None:
        iter_info = html.P([
            html.Strong("Iteration: "),
            f"{exp['iteration']:,}"
        ], className="mb-1 text-muted small")

    # Run count
    run_info = html.P([
        html.Strong("Runs: "),
        f"{exp['run_count']}"
    ], className="mb-1 text-muted small")

    # README indicator
    readme_indicator = None
    if exp['has_readme']:
        readme_indicator = html.Small([
            html.I(className="bi bi-file-earmark-text me-1"),
            "README"
        ], className="text-success")

    return dbc.Card([
        dbc.CardBody([
            html.H5(exp['name'], className="card-title mb-2"),
            status_badge,
            html.Hr(className="my-2"),
            iter_info,
            run_info,
            readme_indicator,
        ]),
        dbc.CardFooter([
            dbc.Button(
                [html.I(className="bi bi-eye me-1"), "View Details"],
                href=f"/experiment/{exp['name']}",
                color="primary",
                size="sm",
                className="w-100"
            )
        ])
    ], className="h-100 shadow-sm hover-shadow")


# Layout
def layout():
    """Generate the home page layout."""

    return html.Div([
        # Header
        dbc.Row([
            dbc.Col([
                html.H2([
                    html.I(className="bi bi-grid-3x3-gap me-2"),
                    "Experiment Gallery"
                ], className="mb-2"),
                html.P(
                    "Browse all BDH experiments, view training status, and access detailed results",
                    className="lead text-muted"
                )
            ]),
        ], className="mb-4"),

        # Filters and controls
        dbc.Row([
            dbc.Col([
                dbc.InputGroup([
                    dbc.InputGroupText(html.I(className="bi bi-search")),
                    dbc.Input(
                        id="search-box",
                        placeholder="Search experiments...",
                        type="text"
                    )
                ])
            ], md=6),
            dbc.Col([
                dbc.ButtonGroup([
                    dbc.Button(
                        [html.I(className="bi bi-arrow-clockwise me-1"), "Refresh"],
                        id="refresh-btn",
                        color="secondary",
                        size="sm",
                        n_clicks=0
                    ),
                    dbc.Button(
                        [html.I(className="bi bi-funnel me-1"), "Filter"],
                        id="filter-btn",
                        color="secondary",
                        outline=True,
                        size="sm"
                    )
                ], className="me-2")
            ], md=6, className="text-end"),
        ], className="mb-4"),

        # Experiment grid
        html.Div(id="experiment-grid"),

        # Auto-refresh interval (every 10 seconds)
        dcc.Interval(
            id='interval-refresh',
            interval=10*1000,  # 10 seconds
            n_intervals=0
        )
    ])


@callback(
    Output("experiment-grid", "children"),
    [Input("refresh-btn", "n_clicks"),
     Input("search-box", "value"),
     Input("interval-refresh", "n_intervals")]
)
def update_experiment_grid(n_clicks, search_term, n_intervals):
    """Update the experiment grid."""

    experiments = scan_experiments()

    # Filter by search term
    if search_term:
        experiments = [
            exp for exp in experiments
            if search_term.lower() in exp['name'].lower()
        ]

    if not experiments:
        return dbc.Alert([
            html.H4("No Experiments Found", className="alert-heading"),
            html.P(f"No experiments found in: {EXPERIMENTS_DIR}"),
            html.Hr(),
            html.P([
                "Create experiments in: ",
                html.Code("experiments/{experiment_name}/")
            ], className="mb-0")
        ], color="warning")

    # Group experiments into rows of 3
    cards = [create_experiment_card(exp) for exp in experiments]

    rows = []
    for i in range(0, len(cards), 3):
        row_cards = cards[i:i+3]
        cols = [dbc.Col(card, md=4, className="mb-4") for card in row_cards]
        rows.append(dbc.Row(cols))

    return html.Div(rows)
