"""
Pedagogies Page

Browse and manage training pedagogies (curriculum strategies).
"""

import dash
from dash import html
import dash_bootstrap_components as dbc

dash.register_page(__name__, path='/pedagogies', title='Pedagogies')


def layout():
    return html.Div([
        dbc.Row([
            dbc.Col([
                html.H2([html.I(className="bi bi-book me-2"), "Pedagogies"], className="mb-3"),
                html.P("Browse and manage training curriculum strategies", className="lead text-muted")
            ])
        ], className="mb-4"),

        dbc.Alert([
            html.H4("Coming Soon", className="alert-heading"),
            html.P("Pedagogy management interface will include:"),
            html.Ul([
                html.Li("Hierarchical Composition: Present all layers every iteration"),
                html.Li("Primitive Drilling: 90% primitives (L0-3), 10% reasoning (L4+)"),
                html.Li("Curriculum Cycling: Repeated epochs to induce grokking"),
                html.Li("Custom pedagogy builder with layer weighting"),
            ]),
            html.Hr(),
            html.P("Currently available pedagogies:", className="mb-2"),
            html.Ul([
                html.Li(html.Code("hierarchical_composition")),
                html.Li(html.Code("primitive_drilling")),
                html.Li(html.Code("curriculum_cycling")),
            ]),
        ], color="info")
    ])
