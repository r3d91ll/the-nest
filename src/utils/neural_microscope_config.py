"""
Neural Microscope Configuration and GPU Allocation

Manages GPU allocation for inference and rendering workloads with
configurable fallback strategies.

Usage:
    allocator = GPUAllocator()
    inference_device = allocator.get_inference_device()
    rendering_device = allocator.get_rendering_device()
"""

import torch
import yaml
from pathlib import Path
from typing import Optional, Dict, Any
import warnings


class GPUAllocator:
    """Manages GPU allocation for Neural Microscope components"""

    DEFAULT_CONFIG = {
        'gpu_allocation': {
            'inference': {
                'device': 'cuda:0',
                'fallback': 'cpu',
                'cpu_fallback': True
            },
            'rendering': {
                'device': 'cuda:0',
                'fallback': None,
                'cpu_fallback': True
            }
        },
        'resource_limits': {
            'max_inference_batch_size': 1,
            'max_points_per_frame': 50000
        },
        'visualization': {
            'backend': 'pyvista',
            'fps_target': 60,
            'animation_speed': 1.0
        }
    }

    def __init__(self, config_path: Optional[Path] = None):
        """
        Initialize GPU allocator.

        Args:
            config_path: Path to YAML config file. If None, uses default config.
        """
        self.config = self._load_config(config_path)
        self.available_gpus = self._detect_available_gpus()

    def _load_config(self, config_path: Optional[Path]) -> Dict[str, Any]:
        """Load configuration from file or use defaults"""
        if config_path is None or not Path(config_path).exists():
            if config_path is not None:
                warnings.warn(f"Config file {config_path} not found, using defaults")
            return self.DEFAULT_CONFIG.copy()

        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)

        # Merge with defaults for any missing keys
        merged = self.DEFAULT_CONFIG.copy()
        merged.update(config)
        return merged

    def _detect_available_gpus(self) -> Dict[int, Dict]:
        """Detect available CUDA GPUs and their properties"""
        if not torch.cuda.is_available():
            return {}

        gpus = {}
        for i in range(torch.cuda.device_count()):
            try:
                props = torch.cuda.get_device_properties(i)
                gpus[i] = {
                    'name': props.name,
                    'memory_total': props.total_memory / 1024**3,  # GB
                    'memory_free': self._get_free_memory(i),
                    'compute_capability': f"{props.major}.{props.minor}"
                }
            except Exception as e:
                warnings.warn(f"Error detecting GPU {i}: {e}")
                continue

        return gpus

    def _get_free_memory(self, device_id: int) -> float:
        """Get free memory on GPU (GB)"""
        try:
            # Save current device
            current_device = torch.cuda.current_device() if torch.cuda.is_available() else None

            torch.cuda.set_device(device_id)
            free_mem = torch.cuda.mem_get_info()[0] / 1024**3

            # Restore previous device
            if current_device is not None:
                torch.cuda.set_device(current_device)

            return free_mem
        except Exception:
            return 0.0

    def get_inference_device(self) -> str:
        """
        Get device for inference workload.

        Returns:
            Device string ('cuda:X' or 'cpu')

        Raises:
            RuntimeError: If no suitable device available
        """
        primary = self.config['gpu_allocation']['inference']['device']
        fallback = self.config['gpu_allocation']['inference']['fallback']
        cpu_fallback = self.config['gpu_allocation']['inference']['cpu_fallback']

        # Try primary
        if self._is_device_available(primary):
            return primary

        # Try fallback
        if fallback and self._is_device_available(fallback):
            print(f"⚠️  Primary device {primary} unavailable, using fallback {fallback}")
            return fallback

        # CPU fallback
        if cpu_fallback:
            print(f"⚠️  No GPU available for inference, using CPU")
            return "cpu"

        raise RuntimeError(
            f"No available device for inference. Primary: {primary}, Fallback: {fallback}"
        )

    def get_rendering_device(self) -> Optional[str]:
        """
        Get device for rendering workload.

        Returns:
            Device string ('cuda:X') or None for CPU OpenGL

        Raises:
            RuntimeError: If no suitable device available and CPU fallback disabled
        """
        primary = self.config['gpu_allocation']['rendering']['device']
        fallback = self.config['gpu_allocation']['rendering']['fallback']
        cpu_fallback = self.config['gpu_allocation']['rendering']['cpu_fallback']

        # Try primary
        if primary and self._is_device_available(primary):
            return primary

        # Try fallback
        if fallback and self._is_device_available(fallback):
            print(f"⚠️  Primary rendering device {primary} unavailable, using fallback {fallback}")
            return fallback

        # CPU fallback (OpenGL)
        if cpu_fallback:
            print(f"ℹ️  No GPU available for rendering, using CPU OpenGL")
            return None

        raise RuntimeError(
            f"No available device for rendering. Primary: {primary}, Fallback: {fallback}"
        )

    def _is_device_available(self, device_str: Optional[str]) -> bool:
        """Check if device is available"""
        if device_str is None:
            return False

        if device_str == "cpu":
            return True

        if not device_str.startswith("cuda:"):
            return False

        try:
            device_id = int(device_str.split(":")[1])
            return device_id in self.available_gpus
        except (ValueError, IndexError):
            return False

    def get_config(self, key_path: str, default: Any = None) -> Any:
        """
        Get configuration value by dot-separated path.

        Args:
            key_path: Dot-separated config path (e.g., 'visualization.fps_target')
            default: Default value if key not found

        Returns:
            Configuration value or default
        """
        keys = key_path.split('.')
        value = self.config

        for key in keys:
            if isinstance(value, dict) and key in value:
                value = value[key]
            else:
                return default

        return value

    def print_allocation_report(self):
        """Print current GPU allocation report"""
        print("=" * 70)
        print("Neural Microscope GPU Allocation Report")
        print("=" * 70)
        print()

        print("Available GPUs:")
        if not self.available_gpus:
            print("  ✗ No CUDA GPUs detected")
        else:
            for gpu_id, props in self.available_gpus.items():
                print(f"  GPU {gpu_id}: {props['name']}")
                print(f"    Memory: {props['memory_free']:.1f}/{props['memory_total']:.1f} GB free")
                print(f"    Compute: {props['compute_capability']}")
        print()

        print("Workload Allocation:")
        try:
            inference_dev = self.get_inference_device()
            print(f"  Inference:  {inference_dev}")
        except RuntimeError as e:
            print(f"  Inference:  ✗ {e}")

        try:
            rendering_dev = self.get_rendering_device()
            print(f"  Rendering:  {rendering_dev or 'CPU OpenGL'}")
        except RuntimeError as e:
            print(f"  Rendering:  ✗ {e}")

        print()
        print("Configuration:")
        viz_config = self.config.get('visualization', {})
        print(f"  Backend:         {viz_config.get('backend', 'N/A')}")
        print(f"  Target FPS:      {viz_config.get('fps_target', 'N/A')}")
        print(f"  Animation Speed: {viz_config.get('animation_speed', 'N/A')}x")

        res_limits = self.config.get('resource_limits', {})
        print(f"  Max Points/Frame: {res_limits.get('max_points_per_frame', 'N/A'):,}")

        print()
        print("=" * 70)


def save_default_config(output_path: Path):
    """Save default configuration to YAML file"""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        yaml.dump(GPUAllocator.DEFAULT_CONFIG, f, default_flow_style=False, sort_keys=False)

    print(f"✓ Default configuration saved to: {output_path}")


if __name__ == '__main__':
    """Test GPU allocator"""
    print("Testing GPUAllocator...\n")

    allocator = GPUAllocator()
    allocator.print_allocation_report()

    # Test device retrieval
    print("\nDevice Assignment Test:")
    print(f"  Inference device: {allocator.get_inference_device()}")
    print(f"  Rendering device: {allocator.get_rendering_device()}")

    # Test config access
    print("\nConfiguration Access Test:")
    print(f"  FPS target: {allocator.get_config('visualization.fps_target')}")
    print(f"  Backend: {allocator.get_config('visualization.backend')}")
    print(f"  Max points: {allocator.get_config('resource_limits.max_points_per_frame')}")
