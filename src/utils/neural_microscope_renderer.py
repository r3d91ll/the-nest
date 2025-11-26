"""
Neural Microscope Temporal Renderer

GPU-accelerated 3D visualization with temporal playback showing
neurons "lighting up" iteration-by-iteration in activation order.

Uses PyVista/VTK for high-performance point cloud rendering.
"""

import numpy as np
import pyvista as pv
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import time

from src.utils.neural_microscope_config import GPUAllocator


class TemporalRenderer:
    """
    GPU-accelerated temporal playback renderer for neuron activations.

    Shows neurons "lighting up" in sequence, iteration-by-iteration,
    with smooth animations and playback controls.
    """

    def __init__(
        self,
        gpu_allocator: Optional[GPUAllocator] = None,
        window_size: Tuple[int, int] = (1920, 1080),
        off_screen: bool = False
    ):
        """
        Initialize temporal renderer.

        Args:
            gpu_allocator: GPU allocator instance
            window_size: Window dimensions (width, height)
            off_screen: If True, render without display (for video export)
        """
        if gpu_allocator is None:
            gpu_allocator = GPUAllocator()

        self.gpu_allocator = gpu_allocator
        self.rendering_device = gpu_allocator.get_rendering_device()
        self.window_size = window_size
        self.off_screen = off_screen

        # Configuration
        self.fps_target = gpu_allocator.get_config('visualization.fps_target', 60)
        self.animation_speed = gpu_allocator.get_config('visualization.animation_speed', 1.0)
        self.max_points = gpu_allocator.get_config('resource_limits.max_points_per_frame', 50000)

        # Rendering state
        self.plotter = None
        self.current_frame = 0
        self.total_frames = 0
        self.is_playing = False

        # Data
        self.activations = []
        self.frames = []  # Pre-computed frame data

        print(f"Temporal Renderer initialized")
        print(f"  Rendering device: {self.rendering_device or 'CPU OpenGL'}")
        print(f"  Target FPS: {self.fps_target}")
        print(f"  Animation speed: {self.animation_speed}x")

    def load_activations(
        self,
        activations: List[Dict],
        input_text: str = "",
        selected_type: str = 'x_sparse',
        selected_char: int = 0
    ):
        """
        Load and prepare activation data for temporal playback.

        Args:
            activations: List of activation records from inference engine
            input_text: Input text for labeling
            selected_type: Activation type to visualize
            selected_char: Character position to focus on
        """
        print(f"\nLoading activations for character {selected_char} ('{input_text[selected_char] if selected_char < len(input_text) else '?'}')")
        print(f"  Total activations: {len(activations):,}")

        # Filter activations
        filtered = [
            act for act in activations
            if act['activation_type'] == selected_type and
               act['char_position'] == selected_char
        ]

        print(f"  After filtering: {len(filtered):,}")

        # Sort by iteration, then by activation value (for temporal ordering)
        filtered.sort(key=lambda x: (x['iteration'], -x['activation_value']))

        self.activations = filtered
        self._prepare_frames()

        print(f"  Prepared {self.total_frames} frames")

    def _prepare_frames(self):
        """
        Pre-compute frame data for smooth playback.

        Each frame shows cumulative activations up to that point
        within the current iteration.
        """
        if not self.activations:
            self.frames = []
            self.total_frames = 0
            return

        # Group by iteration
        by_iteration = {}
        for act in self.activations:
            iter_id = act['iteration']
            if iter_id not in by_iteration:
                by_iteration[iter_id] = []
            by_iteration[iter_id].append(act)

        # Create frames: one frame per iteration showing all activations
        # (we can add more granular frames later for animation)
        frames = []

        for iter_id in sorted(by_iteration.keys()):
            iter_acts = by_iteration[iter_id]

            # Extract coordinates and values
            coords = np.array([[act['x'], act['y'], act['z']] for act in iter_acts])
            values = np.array([act['activation_value'] for act in iter_acts])

            # Limit points if too many
            if len(coords) > self.max_points:
                # Keep highest activations
                indices = np.argsort(values)[-self.max_points:]
                coords = coords[indices]
                values = values[indices]

            frames.append({
                'iteration': iter_id,
                'coords': coords,
                'values': values,
                'count': len(coords),
                'title': f"Iteration {iter_id} - {len(coords):,} neurons"
            })

        self.frames = frames
        self.total_frames = len(frames)
        self.current_frame = 0

    def initialize_plotter(self):
        """Initialize PyVista plotter with custom settings"""
        self.plotter = pv.Plotter(
            window_size=self.window_size,
            off_screen=self.off_screen
        )

        # Set background and lighting
        self.plotter.set_background('black')
        self.plotter.add_light(pv.Light(light_type='headlight'))

        # Add axes
        self.plotter.show_axes()

        # Set camera position
        self.plotter.camera_position = [(45, 45, 100), (45, 45, 12), (0, 0, 1)]

        # Add title text actor (will be updated per frame)
        self.title_actor = self.plotter.add_text(
            "",
            position='upper_edge',
            font_size=14,
            color='white'
        )

        # Add stats text actor
        self.stats_actor = self.plotter.add_text(
            "",
            position='lower_left',
            font_size=10,
            color='lightgray'
        )

    def render_frame(self, frame_idx: int):
        """
        Render a specific frame.

        Args:
            frame_idx: Frame index to render
        """
        if frame_idx < 0 or frame_idx >= self.total_frames:
            return

        frame = self.frames[frame_idx]

        # Clear previous actors (except text and axes)
        self.plotter.clear()

        # Re-add text actors after clear
        self.title_actor = self.plotter.add_text(
            frame['title'],
            position='upper_edge',
            font_size=14,
            color='white'
        )

        stats_text = f"Frame {frame_idx + 1}/{self.total_frames} | {frame['count']:,} neurons"
        self.stats_actor = self.plotter.add_text(
            stats_text,
            position='lower_left',
            font_size=10,
            color='lightgray'
        )

        # Create point cloud
        if len(frame['coords']) > 0:
            point_cloud = pv.PolyData(frame['coords'])
            point_cloud['activation'] = frame['values']

            # Add mesh with color mapping
            self.plotter.add_mesh(
                point_cloud,
                scalars='activation',
                cmap='hot',
                point_size=5,
                render_points_as_spheres=True,
                opacity=0.9,
                clim=[0, frame['values'].max()]
            )

        # Re-add axes
        self.plotter.show_axes()

    def play(self):
        """Start playback animation"""
        if not self.frames:
            print("No frames to play")
            return

        self.initialize_plotter()
        self.is_playing = True

        frame_time = 1.0 / (self.fps_target * self.animation_speed)

        while self.is_playing and self.current_frame < self.total_frames:
            start = time.time()

            self.render_frame(self.current_frame)
            self.plotter.render()

            # Advance frame
            self.current_frame += 1

            # Sleep to maintain target FPS
            elapsed = time.time() - start
            sleep_time = frame_time - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

        # Show final frame
        if self.current_frame >= self.total_frames:
            self.current_frame = self.total_frames - 1
            self.render_frame(self.current_frame)

        self.plotter.show()

    def export_video(self, output_path: Path, fps: int = 30):
        """
        Export animation as MP4 video.

        Args:
            output_path: Output video file path
            fps: Frames per second for video
        """
        if not self.frames:
            print("No frames to export")
            return

        print(f"Exporting video to: {output_path}")
        print(f"  Total frames: {self.total_frames}")
        print(f"  FPS: {fps}")

        self.off_screen = True
        self.initialize_plotter()

        # Open movie writer
        self.plotter.open_movie(str(output_path), framerate=fps)

        # Render each frame
        for frame_idx in range(self.total_frames):
            self.render_frame(frame_idx)
            self.plotter.write_frame()

            if frame_idx % 10 == 0:
                print(f"  Progress: {frame_idx + 1}/{self.total_frames}")

        self.plotter.close()

        print(f"✓ Video exported: {output_path}")

    def export_frame_images(self, output_dir: Path):
        """
        Export each frame as individual PNG image.

        Args:
            output_dir: Directory to save frame images
        """
        if not self.frames:
            print("No frames to export")
            return

        output_dir.mkdir(parents=True, exist_ok=True)

        print(f"Exporting frames to: {output_dir}")

        self.off_screen = True
        self.initialize_plotter()

        for frame_idx in range(self.total_frames):
            self.render_frame(frame_idx)

            output_file = output_dir / f"frame_{frame_idx:04d}.png"
            self.plotter.screenshot(str(output_file))

            if frame_idx % 10 == 0:
                print(f"  Progress: {frame_idx + 1}/{self.total_frames}")

        self.plotter.close()

        print(f"✓ Exported {self.total_frames} frames")


if __name__ == '__main__':
    """Test temporal renderer with sample data"""
    print("Testing Temporal Renderer...")
    print()

    # Create sample activation data
    sample_activations = []
    for iteration in range(6):
        for head in range(4):
            for i in range(100):  # 100 random neurons per head
                x = np.random.randint(0, 90)
                y = np.random.randint(0, 91)
                z = iteration * 4 + head

                sample_activations.append({
                    'iteration': iteration,
                    'head': head,
                    'neuron_id': y * 90 + x,
                    'activation_type': 'x_sparse',
                    'activation_value': np.random.uniform(0.1, 2.0),
                    'char_position': 0,
                    'x': x,
                    'y': y,
                    'z': z
                })

    # Initialize renderer
    renderer = TemporalRenderer(off_screen=False)

    # Load sample data
    renderer.load_activations(sample_activations, input_text="test", selected_type='x_sparse', selected_char=0)

    # Play animation
    print("\nStarting playback...")
    renderer.play()

    print("\n✓ Test complete")
