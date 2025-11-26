"""
Dashboard Configuration Loader

Auto-detects GPUs via nvidia-smi and merges with role assignments from config.yaml.
"""

import subprocess
import yaml
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List
from enum import Enum


class GPURole(Enum):
    TRAINING = "training"
    INFERENCE = "inference"
    DO_NOT_USE = "do_not_use"


class GPUAssignment(Enum):
    OPEN = "open"
    ASSIGNED = "assigned"


@dataclass
class GPUInfo:
    """Information about a single GPU"""
    device_id: str  # e.g., "cuda:0"
    index: int  # e.g., 0
    name: str  # e.g., "NVIDIA RTX A6000"
    memory_mb: int  # Total memory in MB

    # Role configuration (from config.yaml or defaults)
    role: GPURole = GPURole.TRAINING
    assignment: GPUAssignment = GPUAssignment.OPEN
    experiment_id: Optional[str] = None
    notes: str = ""

    @property
    def memory_gb(self) -> float:
        return self.memory_mb / 1024

    @property
    def is_available_for_training(self) -> bool:
        """GPU can be assigned to a new training run"""
        return self.role == GPURole.TRAINING and self.assignment == GPUAssignment.OPEN

    @property
    def is_available_for_inference(self) -> bool:
        """GPU can be used for inference"""
        return self.role == GPURole.INFERENCE


def detect_gpus() -> List[GPUInfo]:
    """
    Auto-detect GPUs using nvidia-smi.

    Returns list of GPUInfo with hardware details.
    Role/assignment info is NOT set here - that comes from config.
    """
    gpus = []

    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=index,name,memory.total', '--format=csv,noheader,nounits'],
            capture_output=True,
            text=True,
            timeout=10
        )

        if result.returncode != 0:
            print(f"Warning: nvidia-smi failed: {result.stderr}")
            return []

        for line in result.stdout.strip().split('\n'):
            if not line.strip():
                continue

            parts = [p.strip() for p in line.split(',')]
            if len(parts) >= 3:
                index = int(parts[0])
                name = parts[1]
                memory_mb = int(float(parts[2]))

                gpus.append(GPUInfo(
                    device_id=f"cuda:{index}",
                    index=index,
                    name=name,
                    memory_mb=memory_mb
                ))

    except FileNotFoundError:
        print("Warning: nvidia-smi not found. No GPUs detected.")
    except subprocess.TimeoutExpired:
        print("Warning: nvidia-smi timed out. No GPUs detected.")
    except Exception as e:
        print(f"Warning: Error detecting GPUs: {e}")

    return gpus


class DashboardConfig:
    """Dashboard configuration with GPU auto-detection"""

    def __init__(self, config_path: Optional[Path] = None):
        if config_path is None:
            config_path = Path(__file__).parent / "config.yaml"

        self.config_path = config_path
        self._config = self._load_config()
        self._gpus: Optional[List[GPUInfo]] = None

    def _load_config(self) -> Dict[str, Any]:
        """Load config from YAML file"""
        if not self.config_path.exists():
            return self._default_config()

        with open(self.config_path) as f:
            config = yaml.safe_load(f)

        return config or self._default_config()

    def _default_config(self) -> Dict[str, Any]:
        """Default configuration"""
        return {
            'gpu_roles': {},
            'tokenizers': {
                'byte-level': {
                    'path': None,
                    'vocab_size': 256,
                    'description': 'Raw byte encoding (0-255)'
                }
            },
            'paths': {
                'experiments_dir': './experiments',
                'datasets_dir': './training-datasets',
                'tokenizers_dir': './src/bdh_tokenizers/tokenizers'
            },
            'dashboard': {
                'refresh_interval_ms': 5000,
                'max_log_lines': 1000
            }
        }

    def save_config(self):
        """Save current config to YAML file"""
        with open(self.config_path, 'w') as f:
            yaml.dump(self._config, f, default_flow_style=False, sort_keys=False)

    # =========================================================================
    # GPU Management
    # =========================================================================

    def get_gpus(self, refresh: bool = False) -> List[GPUInfo]:
        """
        Get all detected GPUs with their role assignments.

        Auto-detects GPUs via nvidia-smi, then applies role assignments from config.
        GPUs not in config default to: role=training, assignment=open
        """
        if self._gpus is None or refresh:
            self._gpus = self._load_gpus()
        return self._gpus

    def _load_gpus(self) -> List[GPUInfo]:
        """Detect GPUs and merge with config roles"""
        detected = detect_gpus()
        gpu_roles = self._config.get('gpu_roles', {}) or {}

        for gpu in detected:
            if gpu.device_id in gpu_roles:
                role_config = gpu_roles[gpu.device_id]
                try:
                    gpu.role = GPURole(role_config.get('role', 'training'))
                except ValueError:
                    print(f"Warning: Invalid GPU role '{role_config.get('role')}' for {gpu.device_id}, using default")
                    gpu.role = GPURole.TRAINING

                # Assignment only applies to training GPUs
                if gpu.role == GPURole.TRAINING:
                    try:
                        gpu.assignment = GPUAssignment(role_config.get('assignment', 'open'))
                    except ValueError:
                        print(f"Warning: Invalid GPU assignment '{role_config.get('assignment')}' for {gpu.device_id}, using default")
                        gpu.assignment = GPUAssignment.OPEN
                    gpu.experiment_id = role_config.get('experiment_id')

                gpu.notes = role_config.get('notes', '')

        return detected

    def set_gpu_role(self, device_id: str, role: GPURole, notes: str = ""):
        """
        Set the role for a GPU.

        If changing to non-training role, clears assignment.
        """
        if 'gpu_roles' not in self._config or self._config['gpu_roles'] is None:
            self._config['gpu_roles'] = {}

        self._config['gpu_roles'][device_id] = {
            'role': role.value,
            'assignment': 'open' if role == GPURole.TRAINING else None,
            'experiment_id': None,
            'notes': notes
        }

        # Refresh cached GPUs
        self._gpus = None
        self.save_config()

    def assign_gpu_to_experiment(self, device_id: str, experiment_id: str):
        """Assign a training GPU to an experiment"""
        gpus = self.get_gpus()
        gpu = next((g for g in gpus if g.device_id == device_id), None)

        if gpu is None:
            raise ValueError(f"GPU {device_id} not found")

        if gpu.role != GPURole.TRAINING:
            raise ValueError(f"GPU {device_id} is not a training GPU (role: {gpu.role.value})")

        if gpu.assignment == GPUAssignment.ASSIGNED:
            raise ValueError(f"GPU {device_id} is already assigned to {gpu.experiment_id}")

        if 'gpu_roles' not in self._config:
            self._config['gpu_roles'] = {}

        if device_id not in self._config['gpu_roles']:
            self._config['gpu_roles'][device_id] = {'role': 'training'}

        self._config['gpu_roles'][device_id]['assignment'] = 'assigned'
        self._config['gpu_roles'][device_id]['experiment_id'] = experiment_id

        self._gpus = None
        self.save_config()

    def release_gpu(self, device_id: str):
        """Release a GPU from its experiment assignment"""
        if 'gpu_roles' not in self._config or device_id not in self._config['gpu_roles']:
            return

        self._config['gpu_roles'][device_id]['assignment'] = 'open'
        self._config['gpu_roles'][device_id]['experiment_id'] = None

        self._gpus = None
        self.save_config()

    def get_available_training_gpus(self) -> List[GPUInfo]:
        """Get GPUs available for new training assignments"""
        return [g for g in self.get_gpus() if g.is_available_for_training]

    def get_inference_gpu(self) -> Optional[GPUInfo]:
        """Get the first available inference GPU"""
        for gpu in self.get_gpus():
            if gpu.is_available_for_inference:
                return gpu
        return None

    # =========================================================================
    # Tokenizer Registry
    # =========================================================================

    def get_tokenizers(self) -> Dict[str, Dict[str, Any]]:
        """Get all registered tokenizers"""
        return self._config.get('tokenizers', {})

    def get_tokenizer_path(self, name: str) -> Optional[str]:
        """Get path for a named tokenizer (None for byte-level)"""
        tokenizers = self.get_tokenizers()
        if name in tokenizers:
            return tokenizers[name].get('path')
        return None

    # =========================================================================
    # Paths
    # =========================================================================

    def get_path(self, name: str) -> Optional[str]:
        """Get a configured path"""
        return self._config.get('paths', {}).get(name)

    @property
    def experiments_dir(self) -> Path:
        return Path(self.get_path('experiments_dir') or './experiments')

    @property
    def datasets_dir(self) -> Path:
        return Path(self.get_path('datasets_dir') or './training-datasets')

    # =========================================================================
    # Dashboard Settings
    # =========================================================================

    @property
    def refresh_interval_ms(self) -> int:
        return self._config.get('dashboard', {}).get('refresh_interval_ms', 5000)

    @property
    def max_log_lines(self) -> int:
        return self._config.get('dashboard', {}).get('max_log_lines', 1000)

    def __repr__(self) -> str:
        gpus = self.get_gpus()
        gpu_summary = []
        for gpu in gpus:
            status = f"{gpu.role.value}"
            if gpu.role == GPURole.TRAINING:
                status += f" ({gpu.assignment.value})"
                if gpu.experiment_id:
                    status += f" -> {gpu.experiment_id}"
            gpu_summary.append(f"  {gpu.device_id}: {gpu.name} ({gpu.memory_gb:.0f}GB) - {status}")

        return (
            "DashboardConfig(\n"
            "  GPUs:\n" + "\n".join(gpu_summary) + "\n"
            f"  Tokenizers: {list(self.get_tokenizers().keys())}\n"
            ")"
        )


# Singleton instance
_config_instance: Optional[DashboardConfig] = None


def get_dashboard_config() -> DashboardConfig:
    """Get or create the global dashboard config instance"""
    global _config_instance
    if _config_instance is None:
        _config_instance = DashboardConfig()
        print("=" * 70)
        print("Dashboard Configuration Loaded")
        print("=" * 70)
        print(_config_instance)
        print("=" * 70)
    return _config_instance


def reload_config():
    """Force reload of config (useful for testing or after changes)"""
    global _config_instance
    _config_instance = None
    return get_dashboard_config()


if __name__ == "__main__":
    config = get_dashboard_config()
    print("\n--- GPU Details ---")
    for gpu in config.get_gpus():
        print(f"{gpu.device_id}: {gpu.name}")
        print(f"  Memory: {gpu.memory_gb:.1f} GB")
        print(f"  Role: {gpu.role.value}")
        print(f"  Assignment: {gpu.assignment.value if gpu.role == GPURole.TRAINING else 'N/A'}")
        print(f"  Available for training: {gpu.is_available_for_training}")
        print(f"  Available for inference: {gpu.is_available_for_inference}")
        print()

    print("\n--- Available Training GPUs ---")
    for gpu in config.get_available_training_gpus():
        print(f"  {gpu.device_id}: {gpu.name} ({gpu.memory_gb:.0f}GB)")

    print("\n--- Inference GPU ---")
    inference_gpu = config.get_inference_gpu()
    if inference_gpu:
        print(f"  {inference_gpu.device_id}: {inference_gpu.name}")
    else:
        print("  None configured")
