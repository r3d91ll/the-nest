"""
Configuration Page - GPU and System Settings

Manage GPU role assignments and other dashboard configuration.
"""

import sys
import dash
from dash import html, dcc, callback, Input, Output, State, ALL, ctx
import dash_bootstrap_components as dbc
import subprocess
from pathlib import Path

dash.register_page(__name__, path='/config', name='Configuration', order=10)

# Import config loader
from dashboard.config_loader import (
    get_dashboard_config,
    reload_config,
    GPURole,
    GPUAssignment,
    detect_gpus
)


_gpu_warning_shown = False  # Only show warning once per session

def get_gpu_utilization():
    """Get current GPU utilization via nvidia-smi"""
    global _gpu_warning_shown
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu',
             '--format=csv,noheader,nounits'],
            capture_output=True,
            text=True,
            timeout=5
        )

        if result.returncode != 0:
            if not _gpu_warning_shown:
                print(f"Warning: nvidia-smi returned non-zero exit code: {result.returncode}", file=sys.stderr)
                _gpu_warning_shown = True
            return {}

        utilization = {}
        for line in result.stdout.strip().split('\n'):
            if not line.strip():
                continue
            parts = [p.strip() for p in line.split(',')]
            if len(parts) >= 5:
                idx = int(parts[0])
                utilization[f"cuda:{idx}"] = {
                    'util_percent': int(parts[1]),
                    'mem_used_mb': int(parts[2]),
                    'mem_total_mb': int(parts[3]),
                    'temp_c': int(parts[4])
                }
        return utilization
    except FileNotFoundError:
        if not _gpu_warning_shown:
            print("Warning: nvidia-smi not found. GPU stats unavailable.", file=sys.stderr)
            _gpu_warning_shown = True
        return {}
    except subprocess.TimeoutExpired:
        if not _gpu_warning_shown:
            print("Warning: nvidia-smi timed out. GPU stats unavailable.", file=sys.stderr)
            _gpu_warning_shown = True
        return {}
    except Exception as e:
        if not _gpu_warning_shown:
            print(f"Warning: GPU stats unavailable: {e}", file=sys.stderr)
            _gpu_warning_shown = True
        return {}


def build_gpu_table_static():
    """Build the static parts of GPU table (doesn't change on refresh)"""
    config = get_dashboard_config()
    gpus = config.get_gpus(refresh=True)

    rows = []
    for gpu in gpus:
        # Role dropdown
        role_dropdown = dcc.Dropdown(
            id={'type': 'gpu-role-dropdown', 'index': gpu.device_id},
            options=[
                {'label': 'Training', 'value': 'training'},
                {'label': 'Inference', 'value': 'inference'},
                {'label': 'Do Not Use', 'value': 'do_not_use'},
            ],
            value=gpu.role.value,
            clearable=False,
            style={'width': '140px'}
        )

        # Assignment status (only for training GPUs)
        if gpu.role == GPURole.TRAINING:
            if gpu.assignment == GPUAssignment.ASSIGNED:
                assignment_badge = dbc.Badge(
                    f"Assigned: {gpu.experiment_id or 'Unknown'}",
                    color="warning",
                    className="me-1"
                )
            else:
                assignment_badge = dbc.Badge("Open", color="success")
        else:
            assignment_badge = dbc.Badge("N/A", color="secondary")

        row = html.Tr([
            # Device ID
            html.Td(html.Strong(gpu.device_id)),

            # GPU Name
            html.Td(gpu.name),

            # Memory
            html.Td(f"{gpu.memory_gb:.0f} GB"),

            # Role dropdown
            html.Td(role_dropdown),

            # Assignment status
            html.Td(assignment_badge, id={'type': 'gpu-assignment', 'index': gpu.device_id}),

            # Utilization - placeholder, updated by callback
            html.Td(id={'type': 'gpu-util', 'index': gpu.device_id}),

            # Memory usage - placeholder, updated by callback
            html.Td(id={'type': 'gpu-mem', 'index': gpu.device_id}),

            # Temperature - placeholder, updated by callback
            html.Td(id={'type': 'gpu-temp', 'index': gpu.device_id}),
        ])
        rows.append(row)

    return dbc.Table([
        html.Thead(html.Tr([
            html.Th("Device"),
            html.Th("GPU"),
            html.Th("Memory"),
            html.Th("Role"),
            html.Th("Assignment"),
            html.Th("Utilization"),
            html.Th("Mem Used"),
            html.Th("Temp"),
        ])),
        html.Tbody(rows)
    ], bordered=True, hover=True, responsive=True, className="mb-0")


def get_util_display(util_percent):
    """Get utilization progress bar display"""
    if util_percent > 80:
        util_color = "danger"
    elif util_percent > 50:
        util_color = "warning"
    else:
        util_color = "success"

    return html.Div([
        dbc.Progress(
            value=util_percent,
            color=util_color,
            style={'height': '20px', 'width': '100px'},
            className="mb-1"
        ),
        html.Small(f"{util_percent}%", className="text-muted")
    ])


# Layout
layout = dbc.Container([
    dbc.Row([
        dbc.Col([
            html.H1([
                html.I(className="bi bi-gear me-3"),
                "Configuration"
            ]),
            html.P("Manage GPU assignments and dashboard settings", className="lead text-muted"),
            html.Hr(),
        ])
    ]),

    # GPU Configuration Section
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader([
                    html.I(className="bi bi-gpu-card me-2"),
                    "GPU Configuration",
                    html.Span([
                        dbc.Button([
                            html.I(className="bi bi-arrow-clockwise me-1"),
                            "Reload Table"
                        ], id='config-reload-btn', color="outline-secondary", size="sm", className="ms-2"),
                    ], className="float-end")
                ]),
                dbc.CardBody([
                    html.Div(id='config-gpu-table'),
                    html.Hr(),
                    html.Div([
                        html.I(className="bi bi-info-circle me-2 text-muted"),
                        html.Small([
                            html.Strong("Training: "), "Available for training runs. ",
                            html.Strong("Inference: "), "Reserved for model testing. ",
                            html.Strong("Do Not Use: "), "Excluded from dashboard."
                        ], className="text-muted")
                    ])
                ])
            ], className="mb-4"),
        ])
    ]),

    # Tokenizer Registry Section
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader([
                    html.I(className="bi bi-file-earmark-text me-2"),
                    "Tokenizer Registry"
                ]),
                dbc.CardBody([
                    html.Div(id='config-tokenizer-table'),
                ])
            ], className="mb-4"),
        ])
    ]),

    # Status messages
    dbc.Row([
        dbc.Col([
            html.Div(id='config-status-message')
        ])
    ]),

    # Auto-refresh interval for GPU stats
    dcc.Interval(id='config-refresh-interval', interval=5000, n_intervals=0),

], fluid=True)


# Callbacks

@callback(
    Output('config-gpu-table', 'children'),
    Input('config-gpu-table', 'id'),  # Trigger once on page load
    Input('config-reload-btn', 'n_clicks'),  # Or when reload button clicked
)
def build_gpu_table_once(_, n_clicks):
    """Build the static GPU table structure on page load or reload"""
    return build_gpu_table_static()


@callback(
    Output({'type': 'gpu-util', 'index': ALL}, 'children'),
    Output({'type': 'gpu-mem', 'index': ALL}, 'children'),
    Output({'type': 'gpu-temp', 'index': ALL}, 'children'),
    Input('config-refresh-interval', 'n_intervals'),
    State({'type': 'gpu-util', 'index': ALL}, 'id'),
)
def update_gpu_stats(n_intervals, util_ids):
    """Update only the dynamic GPU stats (util, mem, temp) on refresh"""
    if not util_ids:
        return [], [], []

    utilization = get_gpu_utilization()
    config = get_dashboard_config()
    gpus = {g.device_id: g for g in config.get_gpus()}

    utils = []
    mems = []
    temps = []

    for id_dict in util_ids:
        device_id = id_dict['index']
        gpu = gpus.get(device_id)
        util = utilization.get(device_id, {})

        util_percent = util.get('util_percent', 0)
        mem_used = util.get('mem_used_mb', 0)
        mem_total = util.get('mem_total_mb', gpu.memory_mb if gpu else 0)
        temp = util.get('temp_c', 0)

        # Utilization display
        utils.append(get_util_display(util_percent))

        # Memory display
        mems.append(html.Small(f"{mem_used/1024:.1f} / {mem_total/1024:.1f} GB"))

        # Temperature display
        temp_class = "text-danger" if temp > 80 else "text-warning" if temp > 60 else "text-success"
        temps.append(html.Span(f"{temp}°C", className=temp_class))

    return utils, mems, temps


@callback(
    Output('config-status-message', 'children'),
    Input({'type': 'gpu-role-dropdown', 'index': ALL}, 'value'),
    State({'type': 'gpu-role-dropdown', 'index': ALL}, 'id'),
    prevent_initial_call=True
)
def update_gpu_role(values, ids):
    """Update GPU role when dropdown changes"""
    if not ctx.triggered_id:
        return ""

    # Get which dropdown was changed
    triggered = ctx.triggered_id
    if isinstance(triggered, dict):
        device_id = triggered['index']

        # Find the new value
        for i, id_dict in enumerate(ids):
            if id_dict['index'] == device_id:
                new_role = values[i]
                break
        else:
            return ""

        try:
            config = get_dashboard_config()
            role_enum = GPURole(new_role)
            config.set_gpu_role(device_id, role_enum)

            return dbc.Alert([
                html.I(className="bi bi-check-circle me-2"),
                f"Updated {device_id} to {new_role}"
            ], color="success", duration=3000, dismissable=True)
        except Exception as e:
            return dbc.Alert([
                html.I(className="bi bi-x-circle me-2"),
                f"Error: {str(e)}"
            ], color="danger", dismissable=True)

    return ""


@callback(
    Output('config-tokenizer-table', 'children'),
    Input('config-tokenizer-table', 'id'),  # Trigger once on page load
)
def refresh_tokenizer_table(_):
    """Build tokenizer registry table"""
    config = get_dashboard_config()
    tokenizers = config.get_tokenizers()

    rows = []
    for name, info in tokenizers.items():
        path = info.get('path')
        vocab_size = info.get('vocab_size', 'Unknown')
        description = info.get('description', '')

        # Check if path exists
        if path is None:
            path_status = dbc.Badge("Built-in", color="info")
            path_display = "N/A (byte-level)"
        else:
            path_obj = Path(path)
            # Resolve relative paths from BDH root (3 levels up from this file)
            resolved_path = path_obj if path_obj.is_absolute() else Path(__file__).parent.parent.parent / path
            if resolved_path.exists():
                path_status = dbc.Badge("OK", color="success")
            else:
                path_status = dbc.Badge("Missing", color="danger")
            path_display = path

        row = html.Tr([
            html.Td(html.Strong(name)),
            html.Td(f"{vocab_size:,}" if isinstance(vocab_size, int) else vocab_size),
            html.Td([
                html.Code(path_display, style={'fontSize': '0.8em'}),
                html.Span(" ", className="ms-2"),
                path_status
            ]),
            html.Td(html.Small(description, className="text-muted")),
        ])
        rows.append(row)

    return dbc.Table([
        html.Thead(html.Tr([
            html.Th("Name"),
            html.Th("Vocab Size"),
            html.Th("Path"),
            html.Th("Description"),
        ])),
        html.Tbody(rows)
    ], bordered=True, hover=True, responsive=True, className="mb-0")
