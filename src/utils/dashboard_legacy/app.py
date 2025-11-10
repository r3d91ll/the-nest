#!/usr/bin/env python3
"""
BDH Unified Dashboard Application

Single web application serving as the central interface for the entire BDH training pipeline.

Features:
- Experiment gallery landing page
- Per-experiment documentation, live monitoring, and model cards
- Experiment creation wizard
- Dataset and pedagogy management
- Model reuse capabilities

Usage:
    python -m src.utils.dashboard.app [--port PORT]

Default port: 8080
"""

import argparse
from pathlib import Path

import dash
from dash import dcc, html
import dash_bootstrap_components as dbc

# Initialize Dash app with multi-page support
app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.BOOTSTRAP, dbc.icons.BOOTSTRAP],
    suppress_callback_exceptions=True,
    use_pages=True
)

app.title = "BDH Training Dashboard"

# Import callbacks (must be after app initialization)
import sys
from pathlib import Path as PathlibPath
sys.path.insert(0, str(PathlibPath(__file__).parent))
from components import inference_callbacks  # noqa: F401 - registers callbacks

# Navigation bar
navbar = dbc.Navbar(
    dbc.Container([
        dbc.Row([
            dbc.Col([
                html.A(
                    dbc.Row([
                        dbc.Col(html.I(className="bi bi-cpu me-2", style={'fontSize': '1.5rem'})),
                        dbc.Col(dbc.NavbarBrand("BDH Training Dashboard", className="ms-2")),
                    ], align="center", className="g-0"),
                    href="/",
                    style={"textDecoration": "none"}
                )
            ], width="auto"),
        ], align="center"),
        dbc.Row([
            dbc.Col([
                dbc.Nav([
                    dbc.NavItem(dbc.NavLink("Experiments", href="/")),
                    dbc.NavItem(dbc.NavLink(
                        [html.I(className="bi bi-chat-dots me-1"), "Inference"],
                        href="/inference",
                        className="text-warning"
                    )),
                    dbc.NavItem(dbc.NavLink("Datasets", href="/datasets")),
                    dbc.NavItem(dbc.NavLink("Pedagogies", href="/pedagogies")),
                    dbc.NavItem(dbc.NavLink("Models", href="/models")),
                    dbc.NavItem(dbc.NavLink(
                        [html.I(className="bi bi-lightbulb me-1"), "Grokking"],
                        href="/grokking",
                        className="text-info"
                    )),
                    dbc.NavItem(dbc.NavLink(
                        [html.I(className="bi bi-plus-circle me-1"), "Create"],
                        href="/create",
                        className="text-success"
                    )),
                ], navbar=True)
            ], width="auto")
        ], align="center")
    ], fluid=True),
    color="dark",
    dark=True,
    className="mb-4"
)

# Main app layout
app.layout = html.Div([
    dcc.Location(id='url', refresh=False),
    navbar,
    dbc.Container([
        dash.page_container
    ], fluid=True)
])


def main():
    """Run the unified dashboard."""
    parser = argparse.ArgumentParser(description='BDH Unified Dashboard')
    parser.add_argument('--port', type=int, default=8080, help='Port to run on (default: 8080)')
    parser.add_argument('--host', type=str, default='0.0.0.0', help='Host to bind to (default: 0.0.0.0)')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode')
    args = parser.parse_args()

    print("=" * 80)
    print("BDH UNIFIED TRAINING DASHBOARD")
    print("=" * 80)
    print(f"🌐 Dashboard URL: http://localhost:{args.port}")
    print(f"📊 Multi-page application with:")
    print(f"   • Experiment Gallery (Home)")
    print(f"   • Experiment Detail Views")
    print(f"   • Dataset Management")
    print(f"   • Pedagogy Management")
    print(f"   • Model Gallery")
    print(f"   • Experiment Creation Wizard")
    print("=" * 80)

    # Run server - debug=False disables hot reload
    app.run(debug=args.debug, host=args.host, port=args.port)


if __name__ == '__main__':
    main()
