"""
Models Page

Browse trained models and their lineage.
"""

import dash
from dash import html
import dash_bootstrap_components as dbc

dash.register_page(__name__, path='/models', title='Models')


def layout():
    return html.Div([
        dbc.Row([
            dbc.Col([
                html.H2([html.I(className="bi bi-cpu-fill me-2"), "Model Gallery"], className="mb-3"),
                html.P("Browse trained models, checkpoints, and model lineage", className="lead text-muted")
            ])
        ], className="mb-4"),

        dbc.Alert([
            html.H4("Coming Soon", className="alert-heading"),
            html.P("Model gallery will include:"),
            html.Ul([
                html.Li("Browse all trained models with architecture details"),
                html.Li("View model lineage (parent models, fine-tuning history)"),
                html.Li("Access checkpoints and model cards"),
                html.Li("Select models as base for new experiments"),
            ]),
            html.Hr(),
            html.P("For now, models are accessed via experiment detail pages", className="mb-0")
        ], color="info")
    ])
