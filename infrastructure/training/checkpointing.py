"""
BDH Checkpoint Management

Reusable checkpoint save/load/cleanup infrastructure.
"""

import torch
from pathlib import Path
from typing import Dict, Any, Optional


class CheckpointManager:
    """
    Manages model checkpoints with automatic cleanup.

    Features:
    - Save checkpoints at specified intervals
    - Auto-cleanup non-interval checkpoints (e.g., keep only 1000, 2000, 3000...)
    - Always maintain 'checkpoint_latest.pt'
    - Load checkpoints for resume
    """

    def __init__(self, output_dir: Path, keep_interval: int = 1000):
        """
        Args:
            output_dir: Base directory for checkpoints
            keep_interval: Only keep checkpoints at this interval (default: 1000)
        """
        self.output_dir = Path(output_dir)
        self.checkpoint_dir = self.output_dir / "checkpoints"
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.keep_interval = keep_interval

    def save(self, model, optimizer, iteration: int, loss: float,
             metadata: Optional[Dict[str, Any]] = None) -> Path:
        """
        Save checkpoint and clean up non-interval checkpoints.

        Args:
            model: PyTorch model
            optimizer: PyTorch optimizer
            iteration: Current training iteration
            loss: Current loss value
            metadata: Optional additional metadata to save

        Returns:
            Path to saved checkpoint
        """
        checkpoint_path = self.checkpoint_dir / f"checkpoint_iter_{iteration}.pt"

        checkpoint_data = {
            'iteration': iteration,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': loss,
            'config': model.config
        }

        if metadata:
            checkpoint_data['metadata'] = metadata

        torch.save(checkpoint_data, checkpoint_path)

        # Clean up non-interval checkpoints
        self._cleanup_checkpoints()

        # Always save latest
        latest_path = self.checkpoint_dir / "checkpoint_latest.pt"
        torch.save(checkpoint_data, latest_path)

        return checkpoint_path

    def _cleanup_checkpoints(self):
        """Remove checkpoints that are not at keep_interval boundaries."""
        for ckpt_file in self.checkpoint_dir.glob("checkpoint_iter_*.pt"):
            try:
                iter_num = int(ckpt_file.stem.split('_')[-1])
                if iter_num % self.keep_interval != 0:
                    ckpt_file.unlink()
            except (ValueError, IndexError):
                # Skip files with unexpected naming
                continue

    def load(self, checkpoint_path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
        """
        Load checkpoint from file.

        Args:
            checkpoint_path: Path to checkpoint file. If None, loads 'checkpoint_latest.pt'

        Returns:
            Checkpoint data dict or None if not found
        """
        if checkpoint_path is None:
            checkpoint_path = self.checkpoint_dir / "checkpoint_latest.pt"

        if not checkpoint_path.exists():
            return None

        return torch.load(checkpoint_path, weights_only=False)

    def resume(self, model, optimizer, checkpoint_path: Optional[Path] = None) -> Optional[int]:
        """
        Resume training from checkpoint.

        Args:
            model: PyTorch model to load state into
            optimizer: PyTorch optimizer to load state into
            checkpoint_path: Path to checkpoint file. If None, loads 'checkpoint_latest.pt'

        Returns:
            Iteration number from checkpoint or None if not found
        """
        checkpoint = self.load(checkpoint_path)
        if checkpoint is None:
            return None

        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        return checkpoint['iteration']

    def list_checkpoints(self) -> list[Path]:
        """
        List all available checkpoints.

        Returns:
            List of checkpoint paths sorted by iteration number
        """
        checkpoints = []
        for ckpt_file in self.checkpoint_dir.glob("checkpoint_iter_*.pt"):
            try:
                iter_num = int(ckpt_file.stem.split('_')[-1])
                checkpoints.append((iter_num, ckpt_file))
            except (ValueError, IndexError):
                continue

        # Sort by iteration number
        checkpoints.sort()
        return [path for _, path in checkpoints]
