"""
The Nest - Landing Page

Model-agnostic neural network training management platform.
"""

import dash
from dash import html, dcc
import dash_bootstrap_components as dbc

dash.register_page(__name__, path='/', name='Home', order=0)

# Layout
layout = html.Div([
    # Centered logo and welcome
    dbc.Row([
        dbc.Col([
            html.Div([
                # Large centered logo
                html.Div([
                    html.I(className="bi bi-egg-fill", style={
                        'fontSize': '150px',
                        'color': '#0d6efd',
                        'marginBottom': '30px'
                    }),
                ], style={'textAlign': 'center'}),

                # App title
                html.H1([
                    "The Nest"
                ], className="text-center mb-3", style={'fontSize': '4rem', 'fontWeight': '300'}),

                # Subtitle
                html.P([
                    "Neural Network Training Management Platform"
                ], className="text-center text-muted lead mb-5"),

                # Navigation cards
                dbc.Row([
                    dbc.Col([
                        dbc.Card([
                            dbc.CardBody([
                                html.I(className="bi bi-activity me-2", style={'fontSize': '2rem'}),
                                html.H4("Monitoring", className="mt-3"),
                                html.P("Track active training runs, view metrics, and monitor system resources",
                                       className="text-muted small"),
                                dbc.Button([
                                    html.I(className="bi bi-arrow-right me-2"),
                                    "Go to Monitoring"
                                ], href="/monitoring", color="primary", className="mt-2")
                            ], className="text-center")
                        ], className="h-100 shadow-sm hover-shadow")
                    ], md=6, className="mb-4"),

                    dbc.Col([
                        dbc.Card([
                            dbc.CardBody([
                                html.I(className="bi bi-graph-up me-2", style={'fontSize': '2rem'}),
                                html.H4("Evaluation", className="mt-3"),
                                html.P("Inference testing, neural microscope visualization, and run comparisons",
                                       className="text-muted small"),
                                dbc.Button([
                                    html.I(className="bi bi-arrow-right me-2"),
                                    "Go to Evaluation"
                                ], href="/evaluation", color="success", className="mt-2")
                            ], className="text-center")
                        ], className="h-100 shadow-sm")
                    ], md=6, className="mb-4"),
                ]),

                dbc.Row([
                    dbc.Col([
                        dbc.Card([
                            dbc.CardBody([
                                html.I(className="bi bi-database me-2", style={'fontSize': '2rem'}),
                                html.H4("Datasets", className="mt-3"),
                                html.P("Manage source datasets, create training datasets, and configure tokenizers",
                                       className="text-muted small"),
                                dbc.Button([
                                    html.I(className="bi bi-arrow-right me-2"),
                                    "Go to Datasets"
                                ], href="/datasets", color="info", className="mt-2", disabled=True)
                            ], className="text-center")
                        ], className="h-100 shadow-sm")
                    ], md=6, className="mb-4"),

                    dbc.Col([
                        dbc.Card([
                            dbc.CardBody([
                                html.I(className="bi bi-play-circle me-2", style={'fontSize': '2rem'}),
                                html.H4("Create Training", className="mt-3"),
                                html.P("Upload training scripts, configure parameters, and launch new runs",
                                       className="text-muted small"),
                                dbc.Button([
                                    html.I(className="bi bi-arrow-right me-2"),
                                    "Go to Create Training"
                                ], href="/create", color="warning", className="mt-2", disabled=True)
                            ], className="text-center")
                        ], className="h-100 shadow-sm")
                    ], md=6, className="mb-4"),
                ]),

                dbc.Row([
                    dbc.Col([
                        dbc.Card([
                            dbc.CardBody([
                                html.I(className="bi bi-gear me-2", style={'fontSize': '2rem'}),
                                html.H4("Configuration", className="mt-3"),
                                html.P("Manage GPU assignments, tokenizer registry, and dashboard settings",
                                       className="text-muted small"),
                                dbc.Button([
                                    html.I(className="bi bi-arrow-right me-2"),
                                    "Go to Configuration"
                                ], href="/config", color="secondary", className="mt-2")
                            ], className="text-center")
                        ], className="h-100 shadow-sm")
                    ], md=6, className="mb-4"),
                ]),

                # Footer info
                html.Hr(className="my-5"),
                html.Div([
                    html.P([
                        html.I(className="bi bi-info-circle me-2"),
                        "Currently supporting: ",
                        html.Strong("BDH (Baby Dragon Hatchling)"),
                        " • Future: Mamba, Transformers, and more"
                    ], className="text-muted small text-center mb-2"),
                    html.P([
                        "v2.0 - Model-Agnostic Training Platform"
                    ], className="text-muted small text-center")
                ])

            ], style={
                'maxWidth': '1200px',
                'margin': '0 auto',
                'padding': '80px 20px'
            })
        ])
    ])
], style={'minHeight': '100vh', 'backgroundColor': '#f8f9fa'})
