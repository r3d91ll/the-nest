"""
Create Experiment Page

Wizard for creating new experiments.
"""

import dash
from dash import html
import dash_bootstrap_components as dbc

dash.register_page(__name__, path='/create', title='Create Experiment')


def layout():
    return html.Div([
        dbc.Row([
            dbc.Col([
                html.H2([html.I(className="bi bi-plus-circle me-2"), "Create New Experiment"], className="mb-3"),
                html.P("5-step wizard to create a new BDH training experiment", className="lead text-muted")
            ])
        ], className="mb-4"),

        dbc.Alert([
            html.H4("Coming Soon", className="alert-heading"),
            html.P("Experiment creation wizard will include:"),
            html.Ol([
                html.Li(html.Strong("Experiment Type: "), "From scratch, fine-tune, or clone existing"),
                html.Li(html.Strong("Basic Info: "), "Name, hypothesis, parent experiment"),
                html.Li(html.Strong("Datasets: "), "Select datasets for each layer (L0-L6)"),
                html.Li(html.Strong("Pedagogy: "), "Choose training curriculum strategy"),
                html.Li(html.Strong("Hardware & Launch: "), "Select GPU, port, and launch"),
            ]),
            html.Hr(),
            html.P([
                "For now, experiments are created manually. See: ",
                html.Code("experiments/phase2_grokking_study/"),
                " for example structure."
            ], className="mb-0")
        ], color="info")
    ])
