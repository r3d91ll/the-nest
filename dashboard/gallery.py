#!/usr/bin/env python3
"""
BDH Experiment Gallery Dashboard

Port 8051 - Browse ALL experiments with their results, figures, and reports.

This dashboard discovers all experiment runs across the BDH project and presents
them in an easy-to-browse gallery format. Each experiment card shows:
- Analysis reports (README, ANALYSIS.md)
- Training history charts
- Visualizations and figures
- Configuration details
- Links to live monitor (if training is active)

Usage:
    python gallery.py [--port PORT]
"""

import argparse
from pathlib import Path

import dash
from dash import dcc, html, Input, Output
import dash_bootstrap_components as dbc

from components.experiment_card import create_experiment_card, find_experiment_runs

# Paths
BDH_ROOT = Path(__file__).parent.parent
EXPERIMENTS_DIR = BDH_ROOT / "experiments"

# Initialize Dash app
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
app.title = "BDH Experiment Gallery"

# Find all experiments
experiments = find_experiment_runs(EXPERIMENTS_DIR)

# Create layout
app.layout = dbc.Container([
    dbc.Row([
        dbc.Col([
            html.H1("🧪 BDH Experiment Gallery", className="mb-4 mt-4"),
            html.P(
                "Browse all experiment results, visualizations, and analysis reports",
                className="lead text-muted"
            ),
            html.P([
                html.Strong(f"{len(experiments)} experiments"),
                " found across all BDH projects"
            ], className="text-muted")
        ])
    ]),

    html.Hr(),

    # Experiment selector
    dbc.Row([
        dbc.Col([
            html.H5("Select Experiment:"),
            dcc.Dropdown(
                id='experiment-selector',
                options=[{'label': name, 'value': name} for name in sorted(experiments.keys(), reverse=True)],
                value=list(sorted(experiments.keys(), reverse=True))[0] if experiments else None,
                clearable=False,
                placeholder="Select an experiment..."
            )
        ], md=8),
        dbc.Col([
            html.Div([
                html.H5("Quick Links:"),
                html.A(
                    "Live Monitor (Port 8050)",
                    href="http://localhost:8050",
                    target="_blank",
                    className="btn btn-sm btn-outline-primary me-2"
                ),
                dbc.Button(
                    "Refresh",
                    id="refresh-btn",
                    color="secondary",
                    size="sm",
                    n_clicks=0
                )
            ])
        ], md=4, className="text-end")
    ], className="mb-4"),

    # Experiment content
    dbc.Row([
        dbc.Col([
            html.Div(id='experiment-content')
        ])
    ]),

    # Footer
    html.Footer([
        html.Hr(),
        html.P([
            "BDH (Baby Dragon Hatchling) Experiment Gallery | ",
            html.A("Port 8050: Live Monitor", href="http://localhost:8050", target="_blank", className="me-3"),
            html.A("Documentation", href="https://github.com", target="_blank")
        ], className="text-center text-muted")
    ], className="mt-5 mb-3")

], fluid=True)


@app.callback(
    Output('experiment-content', 'children'),
    [Input('experiment-selector', 'value'),
     Input('refresh-btn', 'n_clicks')]
)
def update_experiment_view(exp_name, n_clicks):
    """Update the displayed experiment content."""
    # Refresh experiments list on button click
    if n_clicks > 0:
        global experiments
        experiments = find_experiment_runs(EXPERIMENTS_DIR)

    if not exp_name or exp_name not in experiments:
        if not experiments:
            return dbc.Alert([
                html.H4("No Experiments Found", className="alert-heading"),
                html.P(f"No experiment runs found in: {EXPERIMENTS_DIR}"),
                html.Hr(),
                html.P([
                    "Experiments should be in: ",
                    html.Code("experiments/{experiment_name}/runs/{run_name}/")
                ], className="mb-0")
            ], color="warning")
        else:
            return dbc.Alert("Please select an experiment", color="info")

    exp_path = experiments[exp_name]

    # Check if this experiment has an active live monitor
    # (This could be enhanced to actually check if the process is running)
    live_monitor_url = None
    metrics_file = exp_path / "metrics.jsonl"
    if metrics_file.exists():
        # If metrics.jsonl exists, assume live monitor might be available
        live_monitor_url = "http://localhost:8050"

    return create_experiment_card(exp_name, exp_path, live_monitor_url)


def main():
    """Run the gallery dashboard."""
    parser = argparse.ArgumentParser(description='BDH Experiment Gallery Dashboard')
    parser.add_argument('--port', type=int, default=8051, help='Port to run on (default: 8051)')
    parser.add_argument('--host', type=str, default='0.0.0.0', help='Host to bind to (default: 0.0.0.0)')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode')
    args = parser.parse_args()

    print("=" * 80)
    print("BDH EXPERIMENT GALLERY DASHBOARD")
    print("=" * 80)
    print(f"🌐 Dashboard URL: http://localhost:{args.port}")
    print(f"📁 Experiments directory: {EXPERIMENTS_DIR}")
    print(f"🧪 Found {len(experiments)} experiment runs")
    print("=" * 80)

    if not experiments:
        print("\n⚠️  WARNING: No experiments found!")
        print(f"   Looking in: {EXPERIMENTS_DIR}")
        print("   Expected structure: experiments/{experiment_name}/runs/{run_name}/\n")

    app.run(debug=args.debug, host=args.host, port=args.port)


if __name__ == '__main__':
    main()
