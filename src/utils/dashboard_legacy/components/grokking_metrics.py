"""
Grokking Metrics Visualizer for Phase 2 Grokking Study

Provides visualization and detection for 5 grokking criteria:
1. Generalization gap collapse (val_loss - train_loss < 0.05)
2. Plateau → drop pattern (>30% sudden reduction)
3. Sustained improvement trend
4. Cross-modal transfer improvement
5. Statistical stability

Created: 2025-11-02
"""

import numpy as np
import plotly.graph_objs as go
from dash import dcc, html
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass


@dataclass
class GrokkingThresholds:
    """Configurable thresholds for grokking detection."""
    gap_threshold: float = 0.05  # Generalization gap target
    drop_threshold: float = 0.30  # Minimum drop percentage
    stability_threshold: float = 0.02  # Max coefficient of variation
    transfer_improvement: float = 0.15  # Min cross-modal improvement
    plateau_window: int = 50  # Iterations for plateau detection
    stability_window: int = 50  # Iterations for stability calculation
    trend_window: int = 100  # Iterations for trend analysis


class GrokkingMetricsVisualizer:
    """
    Visualizer for grokking detection metrics.

    Creates interactive Plotly visualizations for all 5 grokking criteria
    and provides status cards showing which criteria are met.
    """

    def __init__(self, thresholds: Optional[GrokkingThresholds] = None):
        """
        Initialize visualizer with optional custom thresholds.

        Args:
            thresholds: GrokkingThresholds object with custom values
        """
        self.thresholds = thresholds or GrokkingThresholds()

    def create_grokking_score_banner(self, criteria: Dict[str, bool], score: int) -> html.Div:
        """
        Create large banner showing grokking score X/5.

        Args:
            criteria: Dictionary of criterion name -> boolean status
            score: Number of criteria met (0-5)

        Returns:
            Dash HTML div with banner content
        """
        is_grokking = score >= 3

        # Color based on score
        if is_grokking:
            color = '#00cc00'  # Green
            status_text = "✓ GROKKING DETECTED!"
        elif score >= 2:
            color = '#ff9900'  # Orange
            status_text = "Approaching grokking..."
        else:
            color = '#cc0000'  # Red
            status_text = "Monitoring for grokking..."

        return html.Div([
            html.H1(
                f"GROKKING SCORE: {score}/5",
                style={
                    'color': color,
                    'textAlign': 'center',
                    'fontWeight': 'bold',
                    'marginBottom': '10px'
                }
            ),
            html.H2(
                status_text,
                style={
                    'color': color,
                    'textAlign': 'center',
                    'marginBottom': '20px'
                }
            ),
            html.Div([
                html.Progress(
                    value=score,
                    max=5,
                    style={
                        'width': '80%',
                        'height': '40px',
                        'margin': '0 auto',
                        'display': 'block'
                    }
                )
            ]),
            html.P(
                f"Confidence: {(score/5)*100:.0f}% ({score} of 5 criteria met)",
                style={
                    'textAlign': 'center',
                    'fontSize': '16px',
                    'marginTop': '10px',
                    'color': '#666'
                }
            )
        ], style={
            'backgroundColor': '#f0f0f0',
            'padding': '20px',
            'borderRadius': '10px',
            'marginBottom': '20px',
            'border': f'3px solid {color}'
        })

    def create_criterion_card(self, name: str, met: bool, value: Optional[float] = None,
                            description: str = "") -> html.Div:
        """
        Create status card for individual criterion.

        Args:
            name: Criterion name
            met: Whether criterion is met
            value: Current value (optional)
            description: Additional description text

        Returns:
            Dash HTML div with card content
        """
        color = '#00cc00' if met else '#cccccc'
        icon = "✓" if met else "○"

        value_text = f"[{value:.3f}]" if value is not None else ""

        return html.Div([
            html.H3(
                f"{icon} {name}",
                style={'color': color, 'marginBottom': '5px'}
            ),
            html.P(
                value_text,
                style={'fontSize': '14px', 'color': '#666', 'marginBottom': '5px'}
            ),
            html.P(
                description,
                style={'fontSize': '12px', 'color': '#999'}
            )
        ], style={
            'border': f'2px solid {color}',
            'borderRadius': '5px',
            'padding': '15px',
            'margin': '10px',
            'flex': '1 1 200px',
            'minWidth': '200px',
            'backgroundColor': '#fafafa'
        })

    def create_gap_collapse_plot(self, iterations: List[int], train_loss: List[float],
                                val_loss: List[float]) -> dcc.Graph:
        """
        Create dual-axis plot showing train/val loss and generalization gap.

        Args:
            iterations: List of iteration numbers
            train_loss: Training loss values
            val_loss: Validation loss values

        Returns:
            Dash graph component
        """
        gap = [v - t for v, t in zip(val_loss, train_loss)]

        fig = go.Figure()

        # Train loss
        fig.add_trace(go.Scatter(
            x=iterations,
            y=train_loss,
            name='Train Loss',
            line=dict(color='#1f77b4', width=2),
            mode='lines'
        ))

        # Val loss
        fig.add_trace(go.Scatter(
            x=iterations,
            y=val_loss,
            name='Val Loss',
            line=dict(color='#ff7f0e', width=2),
            mode='lines'
        ))

        # Gap (on secondary y-axis)
        fig.add_trace(go.Scatter(
            x=iterations,
            y=gap,
            name='Generalization Gap',
            fill='tozeroy',
            line=dict(color='#d62728', width=2),
            yaxis='y2',
            mode='lines'
        ))

        # Threshold line
        fig.add_hline(
            y=self.thresholds.gap_threshold,
            line_dash="dash",
            line_color="green",
            line_width=2,
            annotation_text=f"Target Gap < {self.thresholds.gap_threshold}",
            annotation_position="top right",
            yref='y2'
        )

        fig.update_layout(
            title="Generalization Gap Collapse",
            xaxis_title="Iteration",
            yaxis_title="Loss",
            yaxis2=dict(
                title="Generalization Gap (Val - Train)",
                overlaying='y',
                side='right',
                showgrid=False
            ),
            hovermode='x unified',
            height=400,
            legend=dict(x=0, y=1)
        )

        return dcc.Graph(figure=fig, config={'displayModeBar': True})

    def create_plateau_drop_plot(self, iterations: List[int], val_loss: List[float],
                                plateaus: List[Tuple[int, int]],
                                drops: List[Tuple[int, float]]) -> dcc.Graph:
        """
        Create annotated plot showing plateau and drop events.

        Args:
            iterations: List of iteration numbers
            val_loss: Validation loss values
            plateaus: List of (start_iter, end_iter) tuples for plateau regions
            drops: List of (iteration, drop_percentage) tuples for drop events

        Returns:
            Dash graph component
        """
        fig = go.Figure()

        # Val loss line
        fig.add_trace(go.Scatter(
            x=iterations,
            y=val_loss,
            name='Val Loss',
            line=dict(color='#ff7f0e', width=2),
            mode='lines'
        ))

        # Mark plateau regions
        for start, end in plateaus:
            fig.add_vrect(
                x0=start, x1=end,
                fillcolor="gray",
                opacity=0.2,
                layer="below",
                line_width=0,
                annotation_text="Plateau",
                annotation_position="top left"
            )

        # Mark drop events
        for iter_idx, drop_pct in drops:
            if iter_idx < len(val_loss):
                fig.add_annotation(
                    x=iterations[iter_idx],
                    y=val_loss[iter_idx],
                    text=f"↓ {drop_pct:.1%}",
                    showarrow=True,
                    arrowhead=2,
                    arrowsize=1,
                    arrowwidth=2,
                    arrowcolor="green",
                    bgcolor="white",
                    bordercolor="green",
                    borderwidth=2
                )

        fig.update_layout(
            title="Plateau → Drop Pattern Detection",
            xaxis_title="Iteration",
            yaxis_title="Val Loss",
            hovermode='x unified',
            height=400
        )

        return dcc.Graph(figure=fig, config={'displayModeBar': True})

    def create_sustained_improvement_plot(self, iterations: List[int],
                                         val_loss: List[float],
                                         trend_line: Optional[List[float]] = None,
                                         slope: Optional[float] = None,
                                         r_squared: Optional[float] = None) -> dcc.Graph:
        """
        Create plot showing sustained improvement trend.

        Args:
            iterations: List of iteration numbers
            val_loss: Validation loss values
            trend_line: Linear trend line values (optional)
            slope: Trend slope (optional)
            r_squared: R² value for trend (optional)

        Returns:
            Dash graph component
        """
        fig = go.Figure()

        # Val loss
        fig.add_trace(go.Scatter(
            x=iterations,
            y=val_loss,
            name='Val Loss',
            line=dict(color='#ff7f0e', width=2),
            mode='lines'
        ))

        # Moving average (100-iteration window)
        if len(val_loss) >= 100:
            ma_100 = np.convolve(val_loss, np.ones(100)/100, mode='valid')
            ma_iterations = iterations[99:]

            fig.add_trace(go.Scatter(
                x=ma_iterations,
                y=ma_100,
                name='MA-100',
                line=dict(color='#2ca02c', width=2, dash='dot'),
                mode='lines'
            ))

        # Trend line
        if trend_line is not None:
            fig.add_trace(go.Scatter(
                x=iterations,
                y=trend_line,
                name='Trend Line',
                line=dict(color='#d62728', width=2, dash='dash'),
                mode='lines'
            ))

        # Add annotation with slope and R²
        if slope is not None and r_squared is not None:
            annotation_text = f"Slope: {slope:.6f}<br>R²: {r_squared:.3f}"
            fig.add_annotation(
                text=annotation_text,
                xref="paper", yref="paper",
                x=0.02, y=0.98,
                showarrow=False,
                bgcolor="white",
                bordercolor="black",
                borderwidth=1
            )

        fig.update_layout(
            title="Sustained Improvement Trend",
            xaxis_title="Iteration",
            yaxis_title="Val Loss",
            hovermode='x unified',
            height=400
        )

        return dcc.Graph(figure=fig, config={'displayModeBar': True})

    def create_cross_modal_plot(self, iterations: List[int],
                               l3_metrics: List[Dict[str, float]]) -> dcc.Graph:
        """
        Create 3-line plot for image/audio/text L3 validation metrics.

        Args:
            iterations: List of iteration numbers
            l3_metrics: List of dicts with 'image', 'audio', 'text' keys

        Returns:
            Dash graph component
        """
        fig = go.Figure()

        # Define modalities and colors
        modalities = [
            ('image', '#d62728', 'Image Val Acc'),
            ('audio', '#1f77b4', 'Audio Val Acc'),
            ('text', '#2ca02c', 'Text Val Acc')
        ]

        for modality, color, label in modalities:
            values = [m.get(modality, 0) for m in l3_metrics]

            fig.add_trace(go.Scatter(
                x=iterations,
                y=values,
                name=label,
                line=dict(color=color, width=2),
                mode='lines+markers',
                marker=dict(size=4)
            ))

        fig.update_layout(
            title="Cross-Modal Transfer (L3 Validation Metrics)",
            xaxis_title="Iteration",
            yaxis_title="Validation Accuracy",
            hovermode='x unified',
            height=400,
            yaxis=dict(range=[0, 1])
        )

        return dcc.Graph(figure=fig, config={'displayModeBar': True})

    def create_stability_plot(self, iterations: List[int],
                             val_loss: List[float]) -> dcc.Graph:
        """
        Create rolling variance/CV plot showing statistical stability.

        Args:
            iterations: List of iteration numbers
            val_loss: Validation loss values

        Returns:
            Dash graph component
        """
        window = self.thresholds.stability_window

        # Calculate rolling CV
        rolling_cv = []

        for i in range(len(val_loss)):
            if i < window:
                rolling_cv.append(None)
            else:
                recent = val_loss[i-window:i]
                variance = np.var(recent)
                mean = np.mean(recent)
                cv = np.sqrt(variance) / mean if mean > 0 else 0
                rolling_cv.append(cv)

        fig = go.Figure()

        # CV plot
        fig.add_trace(go.Scatter(
            x=iterations,
            y=rolling_cv,
            name=f'Coefficient of Variation (window={window})',
            line=dict(color='#9467bd', width=2),
            mode='lines',
            fill='tozeroy',
            fillcolor='rgba(148, 103, 189, 0.2)'
        ))

        # Stability threshold
        fig.add_hline(
            y=self.thresholds.stability_threshold,
            line_dash="dash",
            line_color="green",
            line_width=2,
            annotation_text=f"Stability Threshold (CV < {self.thresholds.stability_threshold})",
            annotation_position="top right"
        )

        fig.update_layout(
            title="Statistical Stability (Rolling Coefficient of Variation)",
            xaxis_title="Iteration",
            yaxis_title="Coefficient of Variation",
            hovermode='x unified',
            height=400
        )

        return dcc.Graph(figure=fig, config={'displayModeBar': True})


# Detection functions (used by training script and dashboard)

def detect_gap_collapse(train_loss: List[float], val_loss: List[float],
                       threshold: float = 0.05) -> bool:
    """
    Detect if generalization gap has collapsed below threshold.

    Args:
        train_loss: Training loss history
        val_loss: Validation loss history
        threshold: Gap threshold (default 0.05)

    Returns:
        True if current gap < threshold
    """
    if len(train_loss) == 0 or len(val_loss) == 0:
        return False

    current_gap = val_loss[-1] - train_loss[-1]
    return current_gap < threshold


def detect_plateau_drop(val_loss: List[float], plateau_window: int = 50,
                       drop_threshold: float = 0.30) -> Tuple[bool, List[Tuple[int, int]],
                                                              List[Tuple[int, float]]]:
    """
    Detect plateau followed by sudden drop pattern.

    Args:
        val_loss: Validation loss history
        plateau_window: Iterations to detect plateau (default 50)
        drop_threshold: Minimum drop percentage (default 0.30)

    Returns:
        Tuple of (detected, plateau_regions, drop_events)
    """
    if len(val_loss) < plateau_window + 10:
        return False, [], []

    plateaus = []
    drops = []
    detected = False

    # Simple plateau detection: low variance over window
    for i in range(plateau_window, len(val_loss) - 10):
        window = val_loss[i-plateau_window:i]
        variance = np.var(window)

        if variance < 0.01:  # Plateau detected
            plateau_mean = np.mean(window)

            # Check for drop in next 10 iterations
            for j in range(i, min(i+10, len(val_loss))):
                drop_pct = (plateau_mean - val_loss[j]) / plateau_mean

                if drop_pct > drop_threshold:
                    plateaus.append((i-plateau_window, i))
                    drops.append((j, drop_pct))
                    detected = True
                    break

    return detected, plateaus, drops


def detect_sustained_improvement(val_loss: List[float], window: int = 100,
                                 min_r_squared: float = 0.5) -> Tuple[bool, float, float, List[float]]:
    """
    Detect sustained downward trend (not just noise).

    Args:
        val_loss: Validation loss history
        window: Window for trend analysis (default 100)
        min_r_squared: Minimum R² for trend (default 0.5)

    Returns:
        Tuple of (detected, slope, r_squared, trend_line)
    """
    if len(val_loss) < window:
        return False, 0.0, 0.0, []

    recent = val_loss[-window:]
    x = np.arange(len(recent))

    # Linear regression
    coeffs = np.polyfit(x, recent, 1)
    slope = coeffs[0]
    trend_line = np.polyval(coeffs, x)

    # Calculate R²
    ss_res = np.sum((recent - trend_line) ** 2)
    ss_tot = np.sum((recent - np.mean(recent)) ** 2)
    r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

    # Full trend line for entire history
    full_trend = np.polyval(coeffs, np.arange(len(val_loss)) - (len(val_loss) - window))

    detected = (slope < 0) and (r_squared > min_r_squared)

    return detected, slope, r_squared, full_trend.tolist()


def detect_cross_modal_transfer(l3_metrics: List[Dict[str, float]],
                                min_improvement: float = 0.15) -> Tuple[bool, Dict[str, float]]:
    """
    Detect improvement across all modalities.

    Args:
        l3_metrics: List of dicts with 'image', 'audio', 'text' keys
        min_improvement: Minimum improvement required (default 0.15)

    Returns:
        Tuple of (detected, improvement_dict)
    """
    if len(l3_metrics) < 50:
        return False, {}

    improvements = {}
    all_improved = True

    for modality in ['image', 'audio', 'text']:
        early_values = [m.get(modality, 0) for m in l3_metrics[:25]]
        late_values = [m.get(modality, 0) for m in l3_metrics[-25:]]

        early_mean = np.mean(early_values)
        late_mean = np.mean(late_values)
        improvement = late_mean - early_mean

        improvements[modality] = improvement

        if improvement < min_improvement:
            all_improved = False

    return all_improved, improvements


def detect_statistical_stability(val_loss: List[float], window: int = 50,
                                 cv_threshold: float = 0.02) -> Tuple[bool, float]:
    """
    Detect statistical stability (low coefficient of variation).

    Args:
        val_loss: Validation loss history
        window: Window for stability calculation (default 50)
        cv_threshold: Maximum CV for stability (default 0.02)

    Returns:
        Tuple of (stable, current_cv)
    """
    if len(val_loss) < window:
        return False, float('inf')

    recent = val_loss[-window:]
    variance = np.var(recent)
    mean = np.mean(recent)

    cv = np.sqrt(variance) / mean if mean > 0 else float('inf')

    return cv < cv_threshold, cv
