#!/usr/bin/env python3
"""
Experiment Results Dashboard

A simple Dash-based dashboard for viewing all experiment results,
visualizations, and markdown reports.
"""

import os
import json
import base64
from pathlib import Path
from typing import Dict, List, Optional

import dash
from dash import dcc, html, Input, Output, State
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# Paths
RUNS_DIR = Path(__file__).parent.parent / "runs"
DATA_DIR = Path(__file__).parent.parent / "data" / "processed"

# Find all experiment runs
def find_experiment_runs() -> Dict[str, Path]:
    """Find all experiment run directories"""
    experiments = {}

    if RUNS_DIR.exists():
        for run_dir in sorted(RUNS_DIR.iterdir(), reverse=True):
            if run_dir.is_dir():
                experiments[run_dir.name] = run_dir

    return experiments


def load_json_safe(filepath: Path) -> Optional[Dict]:
    """Load JSON file safely"""
    try:
        if filepath.exists():
            with open(filepath, 'r') as f:
                return json.load(f)
    except Exception as e:
        print(f"Error loading {filepath}: {e}")
    return None


def find_visualizations(run_dir: Path) -> List[Path]:
    """Find all PNG visualizations in a run directory"""
    viz_dir = run_dir / "visualizations"
    if viz_dir.exists():
        return sorted(viz_dir.glob("*.png"))
    return []


def find_markdown_reports(run_dir: Path) -> List[Path]:
    """Find all markdown reports in a run directory"""
    md_files = []
    for pattern in ["*.md", "*.MD"]:
        md_files.extend(run_dir.glob(pattern))
    # Sort by name, prioritize ANALYSIS.md and README.md
    priority = {"ANALYSIS.md": 0, "README.md": 1}
    return sorted(md_files, key=lambda p: (priority.get(p.name, 99), p.name))


def load_markdown(md_path: Path) -> Optional[str]:
    """Load markdown file content"""
    try:
        with open(md_path, 'r', encoding='utf-8') as f:
            return f.read()
    except Exception as e:
        print(f"Error loading {md_path}: {e}")
        return None


def encode_image_base64(image_path: Path) -> str:
    """Encode image as base64 for embedding in HTML"""
    try:
        with open(image_path, 'rb') as f:
            encoded = base64.b64encode(f.read()).decode()
        return f"data:image/png;base64,{encoded}"
    except Exception as e:
        print(f"Error encoding {image_path}: {e}")
        return ""


def create_training_history_chart(history_data: Dict) -> go.Figure:
    """Create training history chart from history.json"""
    if not history_data:
        return go.Figure()

    iterations = history_data.get('iterations', [])
    train_loss = history_data.get('train_loss', [])

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=iterations,
        y=train_loss,
        mode='lines+markers',
        name='Training Loss',
        line=dict(color='#1f77b4', width=2)
    ))

    fig.update_layout(
        title="Training Loss History",
        xaxis_title="Iteration",
        yaxis_title="Loss",
        template="plotly_white",
        height=400
    )

    return fig


def create_finetuning_improvement_chart(results_data: Dict) -> go.Figure:
    """Create improvement chart from fine-tuning results"""
    if not results_data or 'improvement' not in results_data:
        return go.Figure()

    improvements = results_data['improvement']

    benchmarks = list(improvements.keys())
    baseline_acc = [improvements[b]['baseline_accuracy'] for b in benchmarks]
    final_acc = [improvements[b]['final_accuracy'] for b in benchmarks]
    improvement_pct = [improvements[b]['improvement_percent'] for b in benchmarks]

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Baseline vs Fine-Tuned Accuracy", "Improvement %"),
        specs=[[{"type": "bar"}, {"type": "bar"}]]
    )

    # Baseline vs Fine-tuned
    fig.add_trace(
        go.Bar(name='Baseline', x=benchmarks, y=baseline_acc, marker_color='#ff7f0e'),
        row=1, col=1
    )
    fig.add_trace(
        go.Bar(name='Fine-Tuned', x=benchmarks, y=final_acc, marker_color='#2ca02c'),
        row=1, col=1
    )

    # Improvement percentages
    fig.add_trace(
        go.Bar(x=benchmarks, y=improvement_pct, marker_color='#1f77b4', showlegend=False),
        row=1, col=2
    )

    fig.update_layout(
        height=500,
        template="plotly_white",
        barmode='group'
    )

    fig.update_xaxes(tickangle=45, row=1, col=1)
    fig.update_xaxes(tickangle=45, row=1, col=2)
    fig.update_yaxes(title_text="Accuracy", row=1, col=1)
    fig.update_yaxes(title_text="Improvement %", row=1, col=2)

    return fig


def create_validation_results_chart(validation_data: Dict) -> go.Figure:
    """Create validation results chart"""
    if not validation_data:
        return go.Figure()

    baseline = validation_data.get('baseline', {})
    finetuned = validation_data.get('finetuned', {})

    if not baseline or not finetuned:
        return go.Figure()

    benchmarks = list(baseline.keys())
    baseline_acc = [baseline[b]['accuracy'] for b in benchmarks]
    finetuned_acc = [finetuned[b]['accuracy'] for b in benchmarks]
    delta = [finetuned_acc[i] - baseline_acc[i] for i in range(len(benchmarks))]

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Validation Accuracy", "Δ Accuracy"),
        specs=[[{"type": "bar"}, {"type": "bar"}]]
    )

    fig.add_trace(
        go.Bar(name='Baseline', x=benchmarks, y=baseline_acc, marker_color='#ff7f0e'),
        row=1, col=1
    )
    fig.add_trace(
        go.Bar(name='Fine-Tuned', x=benchmarks, y=finetuned_acc, marker_color='#2ca02c'),
        row=1, col=1
    )

    colors = ['#d62728' if d < 0 else '#2ca02c' for d in delta]
    fig.add_trace(
        go.Bar(x=benchmarks, y=delta, marker_color=colors, showlegend=False),
        row=1, col=2
    )

    fig.update_layout(
        height=500,
        template="plotly_white",
        barmode='group'
    )

    fig.update_xaxes(tickangle=45, row=1, col=1)
    fig.update_xaxes(tickangle=45, row=1, col=2)
    fig.update_yaxes(title_text="Accuracy", row=1, col=1)
    fig.update_yaxes(title_text="Δ Accuracy", row=1, col=2)

    return fig


def create_summary_stats_table(results_data: Dict) -> html.Div:
    """Create summary statistics table"""
    if not results_data or 'improvement' not in results_data:
        return html.Div("No summary data available")

    improvements = results_data['improvement']

    rows = []
    for benchmark, data in improvements.items():
        rows.append(html.Tr([
            html.Td(benchmark, style={'fontWeight': 'bold'}),
            html.Td(f"{data['baseline_accuracy']:.4f}"),
            html.Td(f"{data['final_accuracy']:.4f}"),
            html.Td(f"+{data['improvement_percent']:.2f}%",
                   style={'color': 'green', 'fontWeight': 'bold'}),
        ]))

    # Calculate average
    avg_baseline = sum(d['baseline_accuracy'] for d in improvements.values()) / len(improvements)
    avg_final = sum(d['final_accuracy'] for d in improvements.values()) / len(improvements)
    avg_improvement = sum(d['improvement_percent'] for d in improvements.values()) / len(improvements)

    rows.append(html.Tr([
        html.Td("AVERAGE", style={'fontWeight': 'bold', 'borderTop': '2px solid black'}),
        html.Td(f"{avg_baseline:.4f}", style={'borderTop': '2px solid black'}),
        html.Td(f"{avg_final:.4f}", style={'borderTop': '2px solid black'}),
        html.Td(f"+{avg_improvement:.2f}%",
               style={'color': 'green', 'fontWeight': 'bold', 'borderTop': '2px solid black'}),
    ]))

    table = dbc.Table([
        html.Thead(html.Tr([
            html.Th("Benchmark"),
            html.Th("Baseline"),
            html.Th("Fine-Tuned"),
            html.Th("Improvement"),
        ])),
        html.Tbody(rows)
    ], bordered=True, hover=True, striped=True, size="sm")

    return table


def create_experiment_card(exp_name: str, exp_path: Path) -> dbc.Card:
    """Create a card for an experiment run"""

    # Load data
    history_data = load_json_safe(exp_path / "history.json")
    results_data = load_json_safe(exp_path / "results.json")
    baseline_data = load_json_safe(exp_path / "baseline_results.json")
    validation_data = load_json_safe(exp_path / "validation" / "validation_results.json")
    config_data = load_json_safe(exp_path / "config.json")
    visualizations = find_visualizations(exp_path)
    markdown_reports = find_markdown_reports(exp_path)

    # Experiment type
    exp_type = "Unknown"
    if "balanced" in exp_name:
        exp_type = "Multi-Domain Training"
    elif "finetune" in exp_name:
        exp_type = "Reward-Modulated Fine-Tuning"

    # Build content
    content = []

    # Header
    content.append(html.H4(exp_name, className="mb-3"))
    content.append(html.P(f"Type: {exp_type}", className="text-muted"))

    # Markdown reports (priority section)
    if markdown_reports:
        content.append(html.Hr())
        content.append(html.H5("📄 Analysis Reports"))

        for md_path in markdown_reports:
            md_content = load_markdown(md_path)
            if md_content:
                report_card = dbc.Card([
                    dbc.CardHeader(
                        html.H6(md_path.name, className="mb-0"),
                        style={'backgroundColor': '#f8f9fa'}
                    ),
                    dbc.CardBody([
                        dcc.Markdown(
                            md_content,
                            style={
                                'maxHeight': '600px',
                                'overflowY': 'auto',
                                'padding': '10px',
                                'backgroundColor': '#ffffff'
                            }
                        )
                    ])
                ], className="mb-3")
                content.append(report_card)

    # Config info
    if config_data:
        content.append(html.Hr())
        content.append(html.H6("Configuration"))
        config_items = []
        for key, value in config_data.items():
            if key not in ['benchmarks']:  # Skip large nested items
                config_items.append(html.Li(f"{key}: {value}"))
        content.append(html.Ul(config_items, style={'fontSize': '0.9em'}))

    # Training history
    if history_data:
        content.append(html.Hr())
        content.append(html.H5("Training History"))
        content.append(dcc.Graph(figure=create_training_history_chart(history_data)))

    # Fine-tuning results
    if results_data and 'improvement' in results_data:
        content.append(html.Hr())
        content.append(html.H5("Fine-Tuning Results"))
        content.append(create_summary_stats_table(results_data))
        content.append(html.Br())
        content.append(dcc.Graph(figure=create_finetuning_improvement_chart(results_data)))

    # Validation results
    if validation_data:
        content.append(html.Hr())
        content.append(html.H5("Validation Results (Clean Benchmarks)"))
        content.append(dcc.Graph(figure=create_validation_results_chart(validation_data)))

    # Visualizations
    if visualizations:
        content.append(html.Hr())
        content.append(html.H5(f"Visualizations ({len(visualizations)})"))

        viz_cards = []
        for viz_path in visualizations:
            viz_name = viz_path.stem.replace('_', ' ').title()
            img_data = encode_image_base64(viz_path)

            if img_data:
                viz_cards.append(
                    dbc.Col([
                        html.H6(viz_name, className="text-center"),
                        html.Img(
                            src=img_data,
                            style={'width': '100%', 'border': '1px solid #ddd', 'borderRadius': '5px'}
                        )
                    ], md=6, className="mb-3")
                )

        content.append(dbc.Row(viz_cards))

    # File locations
    content.append(html.Hr())
    content.append(html.H6("Raw Data Files"))
    file_locations = []

    if history_data:
        file_locations.append(html.Li(html.Code(f"{exp_path}/history.json")))
    if results_data:
        file_locations.append(html.Li(html.Code(f"{exp_path}/results.json")))
    if validation_data:
        file_locations.append(html.Li(html.Code(f"{exp_path}/validation/validation_results.json")))

    if file_locations:
        content.append(html.Ul(file_locations, style={'fontSize': '0.85em'}))

    return dbc.Card(dbc.CardBody(content), className="mb-4")


# Create Dash app
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
app.title = "BDH Experiment Dashboard"

# Find all experiments
experiments = find_experiment_runs()

# Create layout
app.layout = dbc.Container([
    dbc.Row([
        dbc.Col([
            html.H1("🧪 BDH Experiment Dashboard", className="mb-4 mt-4"),
            html.P("Browse all experiment results, visualizations, and metrics", className="lead text-muted")
        ])
    ]),

    html.Hr(),

    dbc.Row([
        dbc.Col([
            html.H5("Select Experiment:"),
            dcc.Dropdown(
                id='experiment-selector',
                options=[{'label': name, 'value': name} for name in experiments.keys()],
                value=list(experiments.keys())[0] if experiments else None,
                clearable=False
            )
        ], md=6)
    ], className="mb-4"),

    dbc.Row([
        dbc.Col([
            html.Div(id='experiment-content')
        ])
    ]),

    html.Footer([
        html.Hr(),
        html.P([
            "BDH (Baby Dragon Hatchling) Experiment Dashboard | ",
            html.A("GitHub", href="https://github.com", target="_blank")
        ], className="text-center text-muted")
    ], className="mt-5 mb-3")

], fluid=True)


@app.callback(
    Output('experiment-content', 'children'),
    Input('experiment-selector', 'value')
)
def update_experiment_view(exp_name):
    """Update the displayed experiment content"""
    if not exp_name or exp_name not in experiments:
        return html.Div("No experiment selected", className="alert alert-warning")

    exp_path = experiments[exp_name]
    return create_experiment_card(exp_name, exp_path)
