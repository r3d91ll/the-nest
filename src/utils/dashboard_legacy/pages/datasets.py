"""
Datasets Page

Browse and manage datasets used across experiments.
"""

import dash
from dash import html
import dash_bootstrap_components as dbc

dash.register_page(__name__, path='/datasets', title='Datasets')


def layout():
    return html.Div([
        dbc.Row([
            dbc.Col([
                html.H2([html.I(className="bi bi-database me-2"), "Datasets"], className="mb-3"),
                html.P("Manage and browse datasets used in BDH training", className="lead text-muted")
            ])
        ], className="mb-4"),

        dbc.Alert([
            html.H4("Coming Soon", className="alert-heading"),
            html.P("Dataset management interface will include:"),
            html.Ul([
                html.Li("Browse all datasets (L0-L6 layer datasets)"),
                html.Li("View dataset statistics and composition"),
                html.Li("Create new datasets or modify existing ones"),
                html.Li("Track which experiments use which datasets"),
            ]),
            html.Hr(),
            html.P("For now, datasets are managed via the file system in experiments/*/data/", className="mb-0")
        ], color="info")
    ])
