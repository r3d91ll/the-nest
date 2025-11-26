"""
Datasets Page - COMING SOON

Features:
- Browse source datasets (HuggingFace, Kaggle, local files)
- Create training datasets (mix proportions, set size)
- Configure tokenizers (BPE, byte-level, etc.)
- Preview dataset samples
"""

import dash
from dash import html
import dash_bootstrap_components as dbc

dash.register_page(__name__, path='/datasets', name='Datasets', order=3)

# Layout
layout = dbc.Container([
    dbc.Row([
        dbc.Col([
            html.Div([
                # Icon
                html.Div([
                    html.I(className="bi bi-database", style={
                        'fontSize': '100px',
                        'color': '#17a2b8',
                        'marginBottom': '30px'
                    }),
                ], style={'textAlign': 'center'}),

                # Title
                html.H1("Dataset Management", className="text-center mb-4"),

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
                            html.Strong("Source Datasets:"),
                            " Browse and manage datasets from HuggingFace, Kaggle, and local files"
                        ]),
                        html.Li([
                            html.Strong("Dataset Builder:"),
                            " Create training datasets by mixing sources with custom proportions"
                        ]),
                        html.Li([
                            html.Strong("Tokenizer Configuration:"),
                            " Choose tokenization strategy (BPE, byte-level, custom vocabularies)"
                        ]),
                        html.Li([
                            html.Strong("Preview & Statistics:"),
                            " Sample dataset content and view token distribution statistics"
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
