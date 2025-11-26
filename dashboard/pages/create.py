"""
Create Training Page - COMING SOON

Features:
- Upload or select training scripts
- Configure training parameters (learning rate, batch size, etc.)
- Choose datasets and tokenizers
- Launch new training runs
- Monitor job queue
"""

import dash
from dash import html
import dash_bootstrap_components as dbc

dash.register_page(__name__, path='/create', name='Create Training', order=4)

# Layout
layout = dbc.Container([
    dbc.Row([
        dbc.Col([
            html.Div([
                # Icon
                html.Div([
                    html.I(className="bi bi-play-circle", style={
                        'fontSize': '100px',
                        'color': '#ffc107',
                        'marginBottom': '30px'
                    }),
                ], style={'textAlign': 'center'}),

                # Title
                html.H1("Create Training Run", className="text-center mb-4"),

                # Coming soon message
                dbc.Alert([
                    html.H4([
                        html.I(className="bi bi-hammer me-2"),
                        "Under Construction"
                    ], className="alert-heading"),
                    html.Hr(),
                    html.P("This page is currently being developed. It will include:"),
                    html.Ul([
                        html.Li([
                            html.Strong("Script Management:"),
                            " Upload custom training scripts or select from existing templates"
                        ]),
                        html.Li([
                            html.Strong("Parameter Configuration:"),
                            " Set learning rate, batch size, optimizer, scheduler, and other hyperparameters"
                        ]),
                        html.Li([
                            html.Strong("Dataset Selection:"),
                            " Choose prepared datasets and configure data loading"
                        ]),
                        html.Li([
                            html.Strong("Run Launcher:"),
                            " Submit training jobs and monitor queue status"
                        ])
                    ]),
                    html.Hr(),
                    html.P([
                        html.I(className="bi bi-info-circle me-2"),
                        "Check back soon! In the meantime, use the Monitoring page to track active training runs."
                    ], className="mb-0")
                ], color="info"),

                # Back button
                html.Div([
                    dbc.Button([
                        html.I(className="bi bi-arrow-left me-2"),
                        "Back to Home"
                    ], href="/", color="primary", size="lg")
                ], className="text-center mt-4")

            ], style={
                'maxWidth': '800px',
                'margin': '0 auto',
                'padding': '80px 20px'
            })
        ])
    ])
], fluid=True)
