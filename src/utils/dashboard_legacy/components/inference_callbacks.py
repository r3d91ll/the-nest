"""
Inference Tab Callbacks

Handles model loading, inference execution, and live activation visualization.
"""

from pathlib import Path
from typing import Dict, Optional, List, Tuple
import torch
import gc
import json
import sys

from dash import callback, Input, Output, State, html
from dash.exceptions import PreventUpdate
import dash_bootstrap_components as dbc

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Add components dir to path
COMPONENTS_DIR = Path(__file__).parent
sys.path.insert(0, str(COMPONENTS_DIR))

# Import BDH model
from src.models.bdh_instrumented import InstrumentedBDH, BDHConfig

# Import visualization functions from same directory
from inference_tab import create_activation_chart, create_empty_activation_chart

# Global state for loaded model (per-session in production, this would use dash.ctx or session storage)
_loaded_models = {}

# Try to import pynvml for GPU safety check
try:
    import pynvml
    pynvml.nvmlInit()
    PYNVML_AVAILABLE = True
except:
    PYNVML_AVAILABLE = False


def check_gpu_safety(device: str) -> Dict:
    """
    Check if it's safe to unload model from GPU.

    Args:
        device: Device string (e.g., 'cuda:0')

    Returns:
        Dict with safety status and GPU stats
    """
    if not device.startswith('cuda'):
        return {'safe': True, 'reason': 'CPU device'}

    if not PYNVML_AVAILABLE:
        return {'safe': True, 'reason': 'GPU monitoring not available'}

    try:
        gpu_id = int(device.split(':')[1])

        # Get GPU utilization
        handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_id)
        utilization = pynvml.nvmlDeviceGetUtilizationRates(handle)
        gpu_util = utilization.gpu

        # Get memory info
        mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        mem_used_gb = mem_info.used / 1e9
        mem_total_gb = mem_info.total / 1e9

        # Safety thresholds
        HIGH_UTIL_THRESHOLD = 80  # 80% GPU utilization = likely training
        HIGH_MEM_THRESHOLD = 5.0  # 5GB+ memory = likely has model loaded

        is_high_util = gpu_util > HIGH_UTIL_THRESHOLD
        is_high_mem = mem_used_gb > HIGH_MEM_THRESHOLD

        if is_high_util and is_high_mem:
            return {
                'safe': False,
                'gpu_util': gpu_util,
                'mem_used': mem_used_gb,
                'mem_total': mem_total_gb,
                'reason': 'High GPU utilization detected - possible training job running!'
            }
        else:
            return {
                'safe': True,
                'gpu_util': gpu_util,
                'mem_used': mem_used_gb,
                'mem_total': mem_total_gb,
                'reason': 'GPU appears idle'
            }
    except Exception as e:
        return {'safe': True, 'reason': f'GPU check failed: {e}'}


def load_model_safe(checkpoint_path: Path, device: str, model_id: str) -> Tuple[Optional[InstrumentedBDH], Optional[str]]:
    """
    Load model with proper cleanup and GPU safety check.

    Args:
        checkpoint_path: Path to checkpoint file
        device: Target device ('cpu', 'cuda:0', etc.)
        model_id: Unique identifier for this model instance

    Returns:
        Tuple of (model, error_message)
    """
    global _loaded_models

    try:
        # Step 1: Check if GPU is already in use (prevent double-loading)
        if device.startswith('cuda'):
            safety = check_gpu_safety(device)
            if not safety['safe']:
                return None, (
                    f"⚠️ GPU {device} appears to be in use!\n\n"
                    f"Utilization: {safety.get('gpu_util', 0):.1f}%\n"
                    f"Memory: {safety.get('mem_used', 0):.1f}GB / {safety.get('mem_total', 0):.1f}GB\n\n"
                    f"This GPU may have an active training job running. "
                    f"Loading a model could cause memory issues or kill the training job.\n\n"
                    f"Suggestions:\n"
                    f"• Choose a different GPU (CPU or another GPU)\n"
                    f"• Stop the training job first\n"
                    f"• Wait for the training job to complete"
                )

        # Step 2: Unload previous model for this ID
        if model_id in _loaded_models:
            del _loaded_models[model_id]

        # Step 3: Free GPU memory
        if device.startswith('cuda'):
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

        # Step 4: Python GC
        gc.collect()

        # Step 5: Load checkpoint (to CPU first)
        checkpoint = torch.load(checkpoint_path, map_location='cpu')

        # Step 5: Get config from checkpoint or run directory
        if 'config' in checkpoint:
            config_dict = checkpoint['config']
        else:
            # Try loading from run directory
            run_dir = checkpoint_path.parent.parent
            config_file = run_dir / 'config.json'
            if config_file.exists():
                with open(config_file) as f:
                    config_dict = json.load(f)
            else:
                return None, f"Config not found in checkpoint or {config_file}"

        # Step 6: Create model config
        model_cfg = BDHConfig(
            vocab_size=256,
            n_embd=config_dict['model']['n_embd'],
            n_layer=config_dict['model']['n_layer'],
            n_head=config_dict['model']['n_head'],
            dropout=config_dict['model'].get('dropout', 0.1)
        )

        # Step 7: Initialize model
        model = InstrumentedBDH(model_cfg)

        # Step 8: Load weights
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        elif 'model' in checkpoint:
            state_dict = checkpoint['model']
        else:
            return None, "No model weights found in checkpoint"

        # Handle torch.compile() checkpoints (strip _orig_mod. prefix)
        if any(k.startswith('_orig_mod.') for k in state_dict.keys()):
            state_dict = {k.replace('_orig_mod.', ''): v for k, v in state_dict.items()}

        model.load_state_dict(state_dict)

        # Step 9: Move to target device
        model.to(device)
        model.eval()

        # Step 10: Store in global dict
        _loaded_models[model_id] = {
            'model': model,
            'device': device,
            'checkpoint_path': str(checkpoint_path),
            'config': config_dict
        }

        return model, None

    except Exception as e:
        return None, f"Error loading model: {str(e)}"


def unload_model_safe(model_id: str, device: str) -> Tuple[bool, str]:
    """
    Unload model and free memory.

    Args:
        model_id: Unique identifier for the model instance
        device: Device the model is on

    Returns:
        Tuple of (success, message)
    """
    global _loaded_models

    try:
        # Remove from global dict
        if model_id in _loaded_models:
            del _loaded_models[model_id]

        # Free GPU memory
        if device.startswith('cuda'):
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

        # Python GC
        gc.collect()

        return True, "Model unloaded successfully"

    except Exception as e:
        return False, f"Error unloading model: {str(e)}"


def compute_layer_activations_from_xy_sparse(xy_sparse: torch.Tensor) -> Dict:
    """
    Compute layer-wise activation statistics from xy_sparse tensor.

    Args:
        xy_sparse: (B, n_layers, nh, T, N) tensor

    Returns:
        Dict with layer activation stats
    """
    if xy_sparse is None or xy_sparse.numel() == 0:
        return {}

    # Debug: check tensor shape
    try:
        tensor_shape = xy_sparse.shape
        # Expected: (B, n_layers, nh, T, N) - 5 dimensions
        if len(tensor_shape) != 5:
            return {'error': f'Unexpected tensor shape: {tensor_shape} (expected 5D)'}

        n_layers = xy_sparse.size(1)
    except Exception as e:
        return {'error': f'Error getting tensor shape: {str(e)}'}

    # Mean activation per layer
    layer_means = []
    active_neuron_counts = []

    for layer_idx in range(n_layers):
        try:
            layer_data = xy_sparse[:, layer_idx]  # (B, nh, T, N)

            # Mean activation magnitude
            mean_act = layer_data.abs().mean().item()
            layer_means.append(mean_act)

            # Count of active neurons (non-zero after ReLU)
            # For each neuron (across nh and N dimensions), check if active anywhere in batch/sequence
            # Average over batch (B) and time (T), then sum over heads (nh) and neurons (N)
            active_mask = (layer_data > 0).float()  # (B, nh, T, N)
            # Average over B (dim 0) and T (dim 2) to get per-head-neuron activity
            # Use separate mean calls to avoid tuple indexing issues
            per_neuron_activity = active_mask.mean(dim=0)  # (nh, T, N)
            per_neuron_activity = per_neuron_activity.mean(dim=1)  # (nh, N)
            # Count neurons that are active (> 0 anywhere)
            active_count = (per_neuron_activity > 0).sum().item()
            active_neuron_counts.append(active_count)
        except Exception as e:
            # If error on a specific layer, add zeros
            layer_means.append(0.0)
            active_neuron_counts.append(0)
            continue

    # Dominant layer (by mean activation)
    dominant_idx = layer_means.index(max(layer_means))
    dominant_value = layer_means[dominant_idx]

    # Dominant layer by active neuron count
    dominant_active_idx = active_neuron_counts.index(max(active_neuron_counts))
    dominant_active_count = active_neuron_counts[dominant_active_idx]

    stats = {
        'dominant_layer': dominant_idx,
        'dominant_value': dominant_value,
        'dominant_active_layer': dominant_active_idx,
        'dominant_active_count': dominant_active_count,
    }

    # Individual layer activations (magnitude)
    for i, mean_act in enumerate(layer_means):
        stats[f'layer_{i}_activation'] = mean_act

    # Individual layer active neuron counts
    for i, active_count in enumerate(active_neuron_counts):
        stats[f'layer_{i}_active_neurons'] = active_count

    return stats


def encode_text(text: str) -> List[int]:
    """Simple byte-level encoding."""
    return [min(255, max(0, ord(c))) for c in text]


def decode_text(tokens: List[int]) -> str:
    """Simple byte-level decoding."""
    return ''.join([chr(min(255, max(0, t))) for t in tokens])


# ============================================================================
# Callbacks
# ============================================================================

@callback(
    Output('inference-model-status', 'children'),
    Output('inference-send-btn', 'disabled'),
    Input('inference-load-btn', 'n_clicks'),
    State('inference-checkpoint-selector', 'value'),
    State('inference-device-selector', 'value'),
    State('inference-experiment-context', 'children'),
    State('inference-run-id', 'children'),
    prevent_initial_call=True
)
def load_model_callback(n_clicks, checkpoint_path, device, experiment_dir, run_id):
    """Load selected checkpoint into memory."""
    if not checkpoint_path or not device:
        return dbc.Alert("Please select checkpoint and device", color="warning"), True

    model_id = f"{experiment_dir}_{run_id}"
    checkpoint_path = Path(checkpoint_path)

    model, error = load_model_safe(checkpoint_path, device, model_id)

    if error:
        return dbc.Alert(error, color="danger"), True

    # Get model info
    model_info = _loaded_models[model_id]
    config = model_info['config']

    # Get GPU memory if on GPU
    gpu_memory_str = "—"
    if device.startswith('cuda') and torch.cuda.is_available():
        gpu_id = int(device.split(':')[1])
        mem_allocated = torch.cuda.memory_allocated(gpu_id) / 1e9
        mem_total = torch.cuda.get_device_properties(gpu_id).total_memory / 1e9
        gpu_memory_str = f"{mem_allocated:.2f}GB / {mem_total:.1f}GB"

    return dbc.Alert([
        html.H6("✓ Model Loaded Successfully", className="alert-heading"),
        html.P(f"Checkpoint: {checkpoint_path.name}", className="mb-1"),
        html.P(f"Device: {device}", className="mb-1"),
        html.P(f"Architecture: {config['model']['n_layer']} layers × {config['model']['n_embd']}D × {config['model']['n_head']} heads", className="mb-1"),
        html.P(f"Memory: {gpu_memory_str}", className="mb-0")
    ], color="success"), False


@callback(
    Output('inference-model-status', 'children', allow_duplicate=True),
    Output('inference-send-btn', 'disabled', allow_duplicate=True),
    Input('inference-unload-btn', 'n_clicks'),
    State('inference-experiment-context', 'children'),
    State('inference-run-id', 'children'),
    prevent_initial_call=True
)
def perform_unload(unload_clicks, experiment_dir, run_id):
    """
    Unload the model that was loaded through this dashboard.

    Simple and safe - only unloads what we loaded, no GPU conflicts.
    """
    if not unload_clicks:
        raise PreventUpdate

    model_id = f"{experiment_dir}_{run_id}"

    if model_id not in _loaded_models:
        return dbc.Alert("No model loaded", color="warning"), True

    # Get device before unloading
    device = _loaded_models[model_id]['device']

    success, message = unload_model_safe(model_id, device)

    if success:
        return dbc.Alert([
            html.H6("✓ Model Unloaded", className="alert-heading"),
            html.P(f"Freed memory on {device}", className="mb-0")
        ], color="info"), True
    else:
        return dbc.Alert([
            html.H6("✗ Unload Failed", className="alert-heading"),
            html.P(message, className="mb-0")
        ], color="danger"), True


@callback(
    Output('inference-chat-history', 'children'),
    Output('inference-activation-chart', 'figure'),
    Output('inference-dominant-layer', 'children'),
    Output('inference-active-neurons', 'children'),
    Output('inference-gpu-memory', 'children'),
    Output('inference-layer-breakdown', 'children'),
    Output('inference-user-input', 'value'),
    Input('inference-send-btn', 'n_clicks'),
    Input('inference-clear-btn', 'n_clicks'),
    State('inference-user-input', 'value'),
    State('inference-device-selector', 'value'),
    State('inference-experiment-context', 'children'),
    State('inference-run-id', 'children'),
    State('inference-chat-history', 'children'),
    prevent_initial_call=True
)
def handle_inference(send_clicks, clear_clicks, user_input, device, experiment_dir, run_id, chat_history):
    """Handle inference execution and chat management."""
    from dash import ctx

    if not ctx.triggered:
        raise PreventUpdate

    button_id = ctx.triggered[0]['prop_id'].split('.')[0]

    model_id = f"{experiment_dir}_{run_id}"

    # Handle clear chat
    if button_id == 'inference-clear-btn':
        empty_chart = create_empty_activation_chart()
        return (
            [html.P("Chat history will appear here...", className="text-muted")],
            empty_chart,
            "—",
            "—",
            "—",
            [html.P("Run inference to see layer-by-layer breakdown...", className="text-muted")],
            ""
        )

    # Handle send (inference)
    if button_id == 'inference-send-btn':
        if not user_input or not user_input.strip():
            raise PreventUpdate

        if model_id not in _loaded_models:
            raise PreventUpdate

        model_info = _loaded_models[model_id]
        model = model_info['model']
        config = model_info['config']
        n_layers = config['model']['n_layer']

        try:
            # Encode input
            input_tokens = encode_text(user_input)
            input_tensor = torch.tensor([input_tokens], dtype=torch.long).to(device)

            # Autoregressive generation parameters
            max_new_tokens = 100  # Generate up to 100 tokens
            temperature = 0.8
            generated_tokens = []

            # Enable activation capture (will capture on last token generation)
            model.eval()

            # Generate tokens autoregressively
            with torch.no_grad():
                current_context = input_tensor

                for _ in range(max_new_tokens):
                    # Truncate context to block_size if needed
                    block_size = config['model'].get('block_size', 256)
                    if current_context.size(1) > block_size:
                        current_context = current_context[:, -block_size:]

                    # Forward pass
                    output = model(current_context)
                    if isinstance(output, tuple):
                        logits, _ = output
                    else:
                        logits = output

                    # Get logits for last position and apply temperature
                    logits = logits[0, -1] / temperature

                    # Sample from distribution (argmax for now, can add top-k/nucleus later)
                    next_token = logits.argmax().item()

                    # Stop on newline or null byte (common stop tokens)
                    if next_token in [10, 0]:  # \n or \0
                        break

                    generated_tokens.append(next_token)

                    # Append to context for next iteration
                    next_token_tensor = torch.tensor([[next_token]], dtype=torch.long).to(device)
                    current_context = torch.cat([current_context, next_token_tensor], dim=1)

            # Now capture activations on the FULL generated sequence
            model.enable_capture()
            with torch.no_grad():
                # Run through model one more time to capture activations
                if current_context.size(1) > block_size:
                    current_context = current_context[:, -block_size:]
                output = model(current_context)

            # Get captured activations
            xy_sparse_list = model.internals.get('xy_sparse', [])
            model.disable_capture()

            # Convert list of tensors to stacked tensor
            if xy_sparse_list:
                try:
                    # Stack: list of (B, nh, T, N) -> (n_layers, B, nh, T, N)
                    # Then transpose to (B, n_layers, nh, T, N)
                    xy_sparse = torch.stack(xy_sparse_list, dim=0).transpose(0, 1)
                except Exception as e:
                    first_shape = xy_sparse_list[0].shape if xy_sparse_list else "unknown"
                    layer_stats = {'error': f'Stacking error. First tensor shape: {first_shape}, Error: {str(e)}'}
                    xy_sparse = None
            else:
                xy_sparse = None

            # Compute layer stats
            if xy_sparse is not None:
                layer_stats = compute_layer_activations_from_xy_sparse(xy_sparse)
            else:
                if 'error' not in locals():
                    layer_stats = {}

            # Decode generated tokens to text
            if generated_tokens:
                response_text = ''.join(chr(t) if 0 <= t < 256 else '?' for t in generated_tokens)
                # Clean up response (remove control characters except space/newline)
                response_text = ''.join(c if c.isprintable() or c in [' ', '\n'] else '' for c in response_text)
                if not response_text.strip():
                    response_text = "[Model generated only whitespace/control characters]"
            else:
                response_text = "[Model generated no tokens]"

            # Update chat history
            new_message_user = html.Div([
                html.Strong("You: ", className="text-primary"),
                html.Span(user_input)
            ], className="mb-2")

            new_message_bot = html.Div([
                html.Strong("Bot: ", className="text-success"),
                html.Span(response_text)
            ], className="mb-2")

            if isinstance(chat_history, list) and len(chat_history) > 0:
                # Filter out placeholder message
                if isinstance(chat_history[0], dict) and chat_history[0].get('type') == 'P':
                    chat_history = []

            updated_history = (chat_history if chat_history else []) + [new_message_user, new_message_bot]

            # Create activation chart
            activation_chart = create_activation_chart(layer_stats, n_layers)

            # Update stats
            dominant_layer_str = f"L{layer_stats.get('dominant_active_layer', 0)}"
            active_neurons_str = f"{int(layer_stats.get('dominant_active_count', 0))}"

            # GPU memory
            gpu_memory_str = "—"
            if device.startswith('cuda') and torch.cuda.is_available():
                gpu_id = int(device.split(':')[1])
                mem_allocated = torch.cuda.memory_allocated(gpu_id) / 1e9
                gpu_memory_str = f"{mem_allocated:.2f}GB"

            # Layer breakdown
            breakdown_rows = []
            for i in range(n_layers):
                active_count = int(layer_stats.get(f'layer_{i}_active_neurons', 0))
                magnitude = layer_stats.get(f'layer_{i}_activation', 0)
                breakdown_rows.append(html.P(
                    f"L{i}: {active_count} active neurons (mag: {magnitude:.4f})",
                    className="mb-1 font-monospace"
                ))

            return (
                updated_history,
                activation_chart,
                dominant_layer_str,
                active_neurons_str,
                gpu_memory_str,
                breakdown_rows,
                ""  # Clear input
            )

        except Exception as e:
            import traceback
            tb_str = traceback.format_exc()
            print(f"ERROR in inference callback: {tb_str}")  # Log to console

            error_message = html.Div([
                html.Strong("Error: ", className="text-danger"),
                html.Span(str(e)),
                html.Hr(),
                html.Pre(tb_str, style={'fontSize': '10px', 'whiteSpace': 'pre-wrap'})
            ], className="mb-2")

            updated_history = (chat_history if chat_history else []) + [error_message]

            return (
                updated_history,
                create_empty_activation_chart(n_layers),
                "—",
                "—",
                "—",
                [html.P("Error during inference", className="text-danger")],
                user_input  # Keep input on error
            )

    raise PreventUpdate
