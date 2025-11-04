#!/usr/bin/env python3
"""
Live Benchmark Monitoring Dashboard

Real-time visualization of BDH model benchmark evaluation progress.
Displays accuracy, predictions, and system metrics as benchmarks run.

Usage:
    python live_monitor_benchmark.py --results results/baseline_20251102 --port 8050
"""

import argparse
import json
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional

import dash
from dash import dcc, html, Input, Output
import plotly.graph_objs as go
import psutil

# ============================================================================
# CONFIGURATION
# ============================================================================

BDH_ROOT = Path(__file__).parent.parent.parent
BENCHMARKS_DIR = BDH_ROOT / "benchmarks"

# ============================================================================
# DATA LOADING
# ============================================================================

class BenchmarkDataLoader:
    """Load and parse benchmark results as they're generated."""

    def __init__(self, results_dir: Path):
        self.results_dir = results_dir
        self.metrics_file = results_dir / "metrics.jsonl"
        self.summary_file = results_dir / "summary.json"
        self.last_position = 0

    def wait_for_metrics(self, timeout: int = 300):
        """Wait for metrics file to be created."""
        if not self.metrics_file.exists():
            print(f"⏳ Waiting for metrics file: {self.metrics_file.name}")
            waited = 0
            while not self.metrics_file.exists() and waited < timeout:
                time.sleep(5)
                waited += 5

            if not self.metrics_file.exists():
                print(f"❌ Metrics file not created after {timeout}s")
                return False
        return True

    def load_new_metrics(self) -> List[Dict]:
        """Load new metrics since last read."""
        if not self.metrics_file.exists():
            return []

        new_metrics = []

        with open(self.metrics_file, 'r') as f:
            # Seek to last position
            f.seek(self.last_position)

            # Read new lines
            for line in f:
                line = line.strip()
                if line:
                    try:
                        new_metrics.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue

            # Update position
            self.last_position = f.tell()

        return new_metrics

    def load_summary(self) -> Optional[Dict]:
        """Load summary file if it exists."""
        if self.summary_file.exists():
            with open(self.summary_file) as f:
                return json.load(f)
        return None


# ============================================================================
# METRICS AGGREGATION
# ============================================================================

class BenchmarkMetrics:
    """Aggregate and compute benchmark metrics."""

    def __init__(self):
        self.all_metrics: List[Dict] = []
        self.by_benchmark: Dict[str, List[Dict]] = {}

    def add_metrics(self, new_metrics: List[Dict]):
        """Add new metrics to aggregation."""
        for metric in new_metrics:
            self.all_metrics.append(metric)

            # Group by benchmark type
            benchmark_type = metric.get('type', 'unknown')
            if benchmark_type not in self.by_benchmark:
                self.by_benchmark[benchmark_type] = []
            self.by_benchmark[benchmark_type].append(metric)

    def get_overall_stats(self) -> Dict:
        """Get overall statistics."""
        if not self.all_metrics:
            return {
                'total': 0,
                'completed': 0,
                'correct': 0,
                'accuracy': 0.0,
                'avg_time': 0.0
            }

        completed = len(self.all_metrics)
        correct = sum(1 for m in self.all_metrics if m.get('correct', False))
        total_time = sum(m.get('inference_time', 0) for m in self.all_metrics)

        return {
            'total': completed,
            'completed': completed,
            'correct': correct,
            'accuracy': correct / completed if completed > 0 else 0.0,
            'avg_time': total_time / completed if completed > 0 else 0.0
        }

    def get_benchmark_stats(self) -> List[Dict]:
        """Get per-benchmark statistics."""
        stats = []

        for benchmark_type, metrics in self.by_benchmark.items():
            completed = len(metrics)
            correct = sum(1 for m in metrics if m.get('correct', False))

            stats.append({
                'type': benchmark_type,
                'completed': completed,
                'correct': correct,
                'accuracy': correct / completed if completed > 0 else 0.0
            })

        return stats

    def get_accuracy_over_time(self) -> tuple:
        """Get accuracy progression over time."""
        if not self.all_metrics:
            return [], []

        indices = []
        accuracies = []

        correct_count = 0
        for i, metric in enumerate(self.all_metrics, 1):
            if metric.get('correct', False):
                correct_count += 1

            indices.append(i)
            accuracies.append(correct_count / i * 100)

        return indices, accuracies

    def get_recent_results(self, n: int = 10) -> List[Dict]:
        """Get most recent results."""
        return self.all_metrics[-n:] if len(self.all_metrics) >= n else self.all_metrics


# ============================================================================
# DASHBOARD APP
# ============================================================================

def create_app(results_dir: Path, port: int = 8050):
    """Create and configure Dash app."""

    # Initialize data loader and metrics
    data_loader = BenchmarkDataLoader(results_dir)
    metrics = BenchmarkMetrics()

    # Wait for metrics file
    if not data_loader.wait_for_metrics():
        print("⚠️  Starting dashboard without metrics file")

    # Create Dash app
    app = dash.Dash(__name__)
    app.title = f"BDH Benchmark Monitor - {results_dir.name}"

    # Layout
    app.layout = html.Div([
        html.Div([
            html.H1("🧪 BDH Benchmark Monitor", style={'display': 'inline-block', 'margin-right': '20px'}),
            html.H3(f"Results: {results_dir.name}", style={'display': 'inline-block', 'color': '#666'}),
        ], style={'padding': '20px', 'background': '#f5f5f5', 'border-bottom': '2px solid #ddd'}),

        # Overall stats
        html.Div(id='overall-stats', style={'padding': '20px'}),

        # Charts
        html.Div([
            html.Div([
                dcc.Graph(id='accuracy-over-time'),
            ], style={'width': '50%', 'display': 'inline-block'}),

            html.Div([
                dcc.Graph(id='benchmark-breakdown'),
            ], style={'width': '50%', 'display': 'inline-block'}),
        ]),

        html.Div([
            html.Div([
                dcc.Graph(id='system-metrics'),
            ], style={'width': '50%', 'display': 'inline-block'}),

            html.Div([
                html.H3("Recent Results"),
                html.Div(id='recent-results', style={'height': '400px', 'overflow-y': 'auto'}),
            ], style={'width': '50%', 'display': 'inline-block', 'padding': '20px'}),
        ]),

        # Auto-refresh
        dcc.Interval(id='interval', interval=5000, n_intervals=0),
    ], style={'font-family': 'Arial, sans-serif'})

    # Callbacks
    @app.callback(
        [Output('overall-stats', 'children'),
         Output('accuracy-over-time', 'figure'),
         Output('benchmark-breakdown', 'figure'),
         Output('system-metrics', 'figure'),
         Output('recent-results', 'children')],
        Input('interval', 'n_intervals')
    )
    def update_dashboard(n):
        # Load new metrics
        new_metrics = data_loader.load_new_metrics()
        metrics.add_metrics(new_metrics)

        # Overall stats
        overall = metrics.get_overall_stats()
        stats_div = html.Div([
            html.Div([
                html.Div([
                    html.H2(f"{overall['completed']}", style={'margin': '0'}),
                    html.P("Problems Completed", style={'margin': '5px 0', 'color': '#666'}),
                ], style={'padding': '20px', 'background': '#e3f2fd', 'border-radius': '5px', 'display': 'inline-block', 'margin': '10px', 'width': '150px', 'text-align': 'center'}),

                html.Div([
                    html.H2(f"{overall['correct']}", style={'margin': '0', 'color': '#4caf50'}),
                    html.P("Correct", style={'margin': '5px 0', 'color': '#666'}),
                ], style={'padding': '20px', 'background': '#e8f5e9', 'border-radius': '5px', 'display': 'inline-block', 'margin': '10px', 'width': '150px', 'text-align': 'center'}),

                html.Div([
                    html.H2(f"{overall['accuracy']*100:.1f}%", style={'margin': '0', 'color': '#2196f3'}),
                    html.P("Accuracy", style={'margin': '5px 0', 'color': '#666'}),
                ], style={'padding': '20px', 'background': '#e1f5fe', 'border-radius': '5px', 'display': 'inline-block', 'margin': '10px', 'width': '150px', 'text-align': 'center'}),

                html.Div([
                    html.H2(f"{overall['avg_time']:.2f}s", style={'margin': '0', 'color': '#ff9800'}),
                    html.P("Avg Time/Problem", style={'margin': '5px 0', 'color': '#666'}),
                ], style={'padding': '20px', 'background': '#fff3e0', 'border-radius': '5px', 'display': 'inline-block', 'margin': '10px', 'width': '150px', 'text-align': 'center'}),
            ]),
        ])

        # Accuracy over time
        indices, accuracies = metrics.get_accuracy_over_time()
        acc_fig = go.Figure()
        acc_fig.add_trace(go.Scatter(
            x=indices,
            y=accuracies,
            mode='lines',
            name='Accuracy',
            line=dict(color='#2196f3', width=2)
        ))
        acc_fig.update_layout(
            title='Accuracy Over Time',
            xaxis_title='Problems Completed',
            yaxis_title='Accuracy (%)',
            height=400,
            hovermode='x unified'
        )

        # Benchmark breakdown
        benchmark_stats = metrics.get_benchmark_stats()
        breakdown_fig = go.Figure()
        if benchmark_stats:
            breakdown_fig.add_trace(go.Bar(
                x=[s['type'].upper() for s in benchmark_stats],
                y=[s['accuracy'] * 100 for s in benchmark_stats],
                text=[f"{s['correct']}/{s['completed']}" for s in benchmark_stats],
                textposition='auto',
                marker_color='#4caf50'
            ))
        breakdown_fig.update_layout(
            title='Accuracy by Benchmark',
            xaxis_title='Benchmark',
            yaxis_title='Accuracy (%)',
            height=400
        )

        # System metrics
        cpu_percent = psutil.cpu_percent(interval=0.1)
        memory = psutil.virtual_memory()

        system_fig = go.Figure()
        system_fig.add_trace(go.Indicator(
            mode="gauge+number",
            value=cpu_percent,
            title={'text': "CPU Usage (%)"},
            domain={'x': [0, 0.45], 'y': [0, 1]},
            gauge={'axis': {'range': [0, 100]},
                   'bar': {'color': "#2196f3"}}
        ))
        system_fig.add_trace(go.Indicator(
            mode="gauge+number",
            value=memory.percent,
            title={'text': "RAM Usage (%)"},
            domain={'x': [0.55, 1], 'y': [0, 1]},
            gauge={'axis': {'range': [0, 100]},
                   'bar': {'color': "#ff9800"}}
        ))
        system_fig.update_layout(height=400)

        # Recent results
        recent = metrics.get_recent_results(10)
        recent_div = []
        for result in reversed(recent):
            is_correct = result.get('correct', False)
            icon = "✓" if is_correct else "✗"
            color = "#4caf50" if is_correct else "#f44336"

            recent_div.append(html.Div([
                html.Span(icon, style={'color': color, 'font-weight': 'bold', 'margin-right': '10px'}),
                html.Span(f"{result.get('type', 'unknown').upper()}", style={'font-weight': 'bold', 'margin-right': '10px'}),
                html.Span(f"({result.get('inference_time', 0):.2f}s)", style={'color': '#999'}),
                html.Br(),
                html.Small(result.get('id', 'unknown'), style={'color': '#666', 'margin-left': '25px'}),
            ], style={'padding': '10px', 'border-bottom': '1px solid #eee'}))

        return stats_div, acc_fig, breakdown_fig, system_fig, recent_div

    return app, port


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='Live benchmark monitoring dashboard')
    parser.add_argument('--results', type=str, required=True,
                        help='Results directory to monitor')
    parser.add_argument('--port', type=int, default=8050,
                        help='Port to run dashboard on (default: 8050)')
    args = parser.parse_args()

    results_dir = Path(args.results)
    if not results_dir.exists():
        print(f"❌ Results directory not found: {results_dir}")
        print(f"   Creating directory...")
        results_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*80}")
    print("BDH BENCHMARK LIVE MONITOR")
    print(f"{'='*80}")
    print(f"Results: {results_dir}")
    print(f"Port: {args.port}")
    print(f"URL: http://localhost:{args.port}")
    print(f"{'='*80}\n")

    app, port = create_app(results_dir, args.port)
    app.run_server(debug=False, host='0.0.0.0', port=port)


if __name__ == "__main__":
    main()
