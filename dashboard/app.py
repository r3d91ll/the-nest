#!/usr/bin/env python3
"""
The Nest - Neural Network Training Management Platform

Model-agnostic training management for deep learning research.
Currently supporting BDH, with planned support for Mamba, Transformers, and more.

Features:
- Monitoring: Track active training runs and metrics
- Evaluation: Model inference, neural microscope, run comparisons
- Datasets: Dataset creation and tokenizer management
- Create Training: Launch new training runs

Usage:
    python -m dashboard.app [--port PORT]

Default port: 8080
"""

import argparse
from pathlib import Path

import dash
from dash import dcc, html
import dash_bootstrap_components as dbc

# Initialize Dash app
app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.BOOTSTRAP, dbc.icons.BOOTSTRAP],
    suppress_callback_exceptions=True,
    use_pages=True  # Enable multi-page support
)

app.title = "The Nest - Training Platform"

# Navigation bar
navbar = dbc.Navbar(
    dbc.Container([
        dbc.Row([
            # Logo and Brand
            dbc.Col([
                html.A(
                    dbc.Row([
                        dbc.Col(html.I(className="bi bi-egg-fill me-2", style={'fontSize': '1.5rem'})),
                        dbc.Col(dbc.NavbarBrand("The Nest", className="ms-2")),
                    ], align="center", className="g-0"),
                    href="/",
                    style={"textDecoration": "none"},
                )
            ], width="auto"),

            # Dropdown Menu
            dbc.Col([
                dbc.Nav([
                    dbc.DropdownMenu([
                        dbc.DropdownMenuItem([
                            html.I(className="bi bi-activity me-2"),
                            "Monitoring"
                        ], href="/monitoring"),
                        dbc.DropdownMenuItem([
                            html.I(className="bi bi-graph-up me-2"),
                            "Evaluation"
                        ], href="/evaluation"),
                        dbc.DropdownMenuItem(divider=True),
                        dbc.DropdownMenuItem([
                            html.I(className="bi bi-database me-2"),
                            "Datasets"
                        ], href="/datasets", disabled=True),
                        dbc.DropdownMenuItem([
                            html.I(className="bi bi-play-circle me-2"),
                            "Create Training"
                        ], href="/create", disabled=True),
                        dbc.DropdownMenuItem(divider=True),
                        dbc.DropdownMenuItem([
                            html.I(className="bi bi-gear me-2"),
                            "Configuration"
                        ], href="/config"),
                    ], label="Menu", nav=True, className="ms-2"),
                ], navbar=True, className="me-auto"),
            ], className="flex-grow-1"),

            # Version badge
            dbc.Col([
                html.Div([
                    html.Span("v2.0 - Model Agnostic", className="badge bg-success")
                ])
            ], className="ms-auto text-end", width="auto"),
        ], className="w-100 align-items-center"),
    ], fluid=True),
    color="dark",
    dark=True,
    className="mb-3",
)

# Layout
app.layout = html.Div([
    navbar,
    dbc.Container([
        dash.page_container  # Pages will be rendered here
    ], fluid=True)
])


def main():
    parser = argparse.ArgumentParser(description="The Nest - Neural Network Training Management Platform")
    parser.add_argument('--port', type=int, default=8080, help='Port to run dashboard on (default: 8080)')
    parser.add_argument('--host', type=str, default='0.0.0.0', help='Host to bind to (default: 0.0.0.0)')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode (default: False)')
    args = parser.parse_args()

    print("=" * 70)
    print("The Nest v2.0 - Neural Network Training Management Platform")
    print("=" * 70)
    print(f"\nStarting dashboard on http://localhost:{args.port}")
    print("\nFeatures:")
    print("  ✓ Monitoring: Track active training runs")
    print("  ✓ Evaluation: Inference, visualization, comparisons (coming soon)")
    print("  ✓ Datasets: Dataset management (coming soon)")
    print("  ✓ Create Training: Launch new runs (coming soon)")
    print("\nCurrently Supporting:")
    print("  • BDH (Baby Dragon Hatchling)")
    print("  • Future: Mamba, Transformers, and more")
    print("\nPress Ctrl+C to stop")
    print("=" * 70)
    print()

    app.run(
        host=args.host,
        port=args.port,
        debug=args.debug
    )


if __name__ == '__main__':
    main()
