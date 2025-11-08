"""
Experiment Card Component

Reusable component for displaying experiment results, visualizations, and reports.
"""

import json
import base64
from pathlib import Path
from typing import Dict, List, Optional

from dash import dcc, html
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def find_experiment_runs(experiments_dir: Path) -> Dict[str, Path]:
    """
    Find all experiment run directories and README-only experiments.

    Auto-discovery pattern: Think of experiments_dir as a webroot.
    If you create a directory and drop in an EXPERIMENT_NOTES.md, it will be discovered.

    Args:
        experiments_dir: Root directory to search for experiments

    Returns:
        Dictionary mapping experiment names to their paths
        - README-only experiments: "experiment_name" -> experiment_dir
        - Run directories: "experiment_name/run_name" -> run_dir
    """
    experiments = {}

    if experiments_dir.exists():
        for exp_dir in experiments_dir.iterdir():
            if not exp_dir.is_dir():
                continue

            # Check for EXPERIMENT_NOTES.md at experiment root level
            readme_path = exp_dir / "EXPERIMENT_NOTES.md"
            has_readme = readme_path.exists()

            # Look for actual training runs
            runs_dir = exp_dir / "runs"
            has_runs = False

            if runs_dir.exists():
                for run_dir in sorted(runs_dir.iterdir(), reverse=True):
                    if run_dir.is_dir():
                        # Found a run directory
                        has_runs = True
                        exp_name = f"{exp_dir.name}/{run_dir.name}"
                        experiments[exp_name] = run_dir

            # If experiment has README but no runs, add as README-only experiment
            if has_readme and not has_runs:
                experiments[exp_dir.name] = exp_dir

    return experiments


def load_json_safe(filepath: Path) -> Optional[Dict]:
    """Load JSON file safely."""
    try:
        if filepath.exists():
            with open(filepath, 'r') as f:
                return json.load(f)
    except Exception as e:
        print(f"Error loading {filepath}: {e}")
    return None


def load_jsonl_safe(filepath: Path) -> List[Dict]:
    """Load JSONL file safely."""
    data = []
    try:
        if filepath.exists():
            with open(filepath, 'r') as f:
                for line in f:
                    try:
                        data.append(json.loads(line.strip()))
                    except json.JSONDecodeError:
                        continue
    except Exception as e:
        print(f"Error loading {filepath}: {e}")
    return data


def find_visualizations(run_dir: Path) -> List[Path]:
    """Find all PNG visualizations in a run directory."""
    viz_paths = []

    # Check common visualization directories
    for viz_dir_name in ["visualizations", "figures", "plots"]:
        viz_dir = run_dir / viz_dir_name
        if viz_dir.exists():
            viz_paths.extend(sorted(viz_dir.glob("*.png")))

    return viz_paths


def find_markdown_reports(run_dir: Path) -> List[Path]:
    """Find all markdown reports in a run directory."""
    md_files = []
    for pattern in ["*.md", "*.MD"]:
        md_files.extend(run_dir.glob(pattern))

    # Sort by name, prioritize ANALYSIS.md and EXPERIMENT_NOTES.md
    priority = {"ANALYSIS.md": 0, "EXPERIMENT_NOTES.md": 1}
    return sorted(md_files, key=lambda p: (priority.get(p.name, 99), p.name))


def load_markdown(md_path: Path) -> Optional[str]:
    """Load markdown file content."""
    try:
        with open(md_path, 'r', encoding='utf-8') as f:
            return f.read()
    except Exception as e:
        print(f"Error loading {md_path}: {e}")
        return None


def encode_image_base64(image_path: Path) -> str:
    """Encode image as base64 for embedding in HTML."""
    try:
        with open(image_path, 'rb') as f:
            encoded = base64.b64encode(f.read()).decode()
        return f"data:image/png;base64,{encoded}"
    except Exception as e:
        print(f"Error encoding {image_path}: {e}")
        return ""


def create_training_history_chart(history_data: Optional[Dict], metrics_data: Optional[List[Dict]]) -> go.Figure:
    """
    Create training history chart from history.json or metrics.jsonl.

    Args:
        history_data: Data from history.json (if exists)
        metrics_data: Data from metrics.jsonl (if exists)

    Returns:
        Plotly figure
    """
    fig = go.Figure()

    # Try history.json first (reasoning_engine format)
    if history_data:
        iterations = history_data.get('iterations', [])
        train_loss = history_data.get('train_loss', [])

        if iterations and train_loss:
            fig.add_trace(go.Scatter(
                x=iterations,
                y=train_loss,
                mode='lines+markers',
                name='Training Loss',
                line=dict(color='#1f77b4', width=2)
            ))

    # Try metrics.jsonl (live monitoring format)
    elif metrics_data:
        iterations = [m['iteration'] for m in metrics_data if 'loss' in m]
        losses = [m['loss'] for m in metrics_data if 'loss' in m]

        if iterations and losses:
            fig.add_trace(go.Scatter(
                x=iterations,
                y=losses,
                mode='lines',
                name='Training Loss',
                line=dict(color='#e74c3c', width=2)
            ))

    if not fig.data:
        return go.Figure().add_annotation(
            text="No training data available",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=16, color='gray')
        )

    fig.update_layout(
        title="Training Loss History",
        xaxis_title="Iteration",
        yaxis_title="Loss",
        template="plotly_white",
        height=400
    )

    return fig


def create_experiment_card(exp_name: str, exp_path: Path, live_monitor_url: Optional[str] = None) -> dbc.Card:
    """
    Create a card for an experiment run or README-only experiment.

    Args:
        exp_name: Name of the experiment
        exp_path: Path to the experiment run directory or experiment root
        live_monitor_url: Optional URL to live monitor (if training is active)

    Returns:
        Dash Bootstrap Card component
    """
    # Load data
    history_data = load_json_safe(exp_path / "history.json")
    metrics_data = load_jsonl_safe(exp_path / "metrics.jsonl")
    results_data = load_json_safe(exp_path / "results.json")
    config_data = load_json_safe(exp_path / "config.json")
    visualizations = find_visualizations(exp_path)
    markdown_reports = find_markdown_reports(exp_path)

    # Determine if this is a README-only experiment (no training data yet)
    is_readme_only = (
        not history_data and
        not metrics_data and
        not results_data and
        markdown_reports
    )

    # Build content
    content = []

    # Header
    content.append(html.H4(exp_name, className="mb-3"))

    # Status badge for README-only experiments
    if is_readme_only:
        content.append(
            dbc.Badge(
                "Experiment Design (No Training Data Yet)",
                color="info",
                className="mb-3"
            )
        )

    # Live monitor link
    if live_monitor_url:
        content.append(
            dbc.Alert([
                html.I(className="bi bi-activity me-2"),
                "Training in progress - ",
                html.A("View Live Monitor", href=live_monitor_url, target="_blank", className="alert-link")
            ], color="info", className="mb-3")
        )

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
    if history_data or metrics_data:
        content.append(html.Hr())
        content.append(html.H5("Training History"))
        content.append(dcc.Graph(figure=create_training_history_chart(history_data, metrics_data)))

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
    if metrics_data:
        file_locations.append(html.Li(html.Code(f"{exp_path}/metrics.jsonl")))
    if results_data:
        file_locations.append(html.Li(html.Code(f"{exp_path}/results.json")))

    if file_locations:
        content.append(html.Ul(file_locations, style={'fontSize': '0.85em'}))

    return dbc.Card(dbc.CardBody(content), className="mb-4")
