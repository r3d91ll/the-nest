#!/usr/bin/env python3
"""
BDH Dashboard v2.0 - Clean, BDH-Native Implementation

Built from scratch with correct BDH terminology and concepts.
No Transformer assumptions.

Key principles:
- "Iterations" not "Layers" (shared parameters applied repeatedly)
- "Block size" = training batch size, NOT context window
- Hebbian learning = synaptic strengthening, not just gradient descent
- Unlimited sequence length via recurrent state

See: ../../TRANSFORMER_VS_BDH.md for architectural details

Usage:
    python -m src.utils.dashboard_v2.app [--port PORT]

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

app.title = "BDH Training Dashboard v2"

# Navigation bar
navbar = dbc.Navbar(
    dbc.Container([
        dbc.Row([
            dbc.Col([
                html.A(
                    dbc.Row([
                        dbc.Col(html.I(className="bi bi-brain me-2", style={'fontSize': '1.5rem'})),
                        dbc.Col(dbc.NavbarBrand("BDH Dashboard", className="ms-2")),
                    ], align="center", className="g-0"),
                    href="/",
                    style={"textDecoration": "none"},
                )
            ], width="auto"),
            dbc.Col([
                html.Div([
                    html.Span("Baby Dragon Hatchling", className="text-muted small me-3"),
                    html.Span("v2.0 - BDH-Native", className="badge bg-success")
                ])
            ], className="ms-auto text-end"),
        ], className="w-100"),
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
    parser = argparse.ArgumentParser(description="BDH Training Dashboard v2")
    parser.add_argument('--port', type=int, default=8080, help='Port to run dashboard on (default: 8080)')
    parser.add_argument('--host', type=str, default='0.0.0.0', help='Host to bind to (default: 0.0.0.0)')
    args = parser.parse_args()

    print("=" * 70)
    print("BDH Dashboard v2.0 - Clean BDH-Native Implementation")
    print("=" * 70)
    print(f"\nStarting dashboard on http://localhost:{args.port}")
    print("\nKey Features:")
    print("  ✓ Correct BDH terminology (iterations, not layers)")
    print("  ✓ Hebbian learning metrics")
    print("  ✓ Unlimited sequence visualization")
    print("  ✓ No Transformer assumptions")
    print("\nPress Ctrl+C to stop")
    print("=" * 70)
    print()

    app.run(
        host=args.host,
        port=args.port,
        debug=True
    )


if __name__ == '__main__':
    main()
