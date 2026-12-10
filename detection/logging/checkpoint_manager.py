from pathlib import Path
import numpy as np


class CheckpointManager:
    """Saves best.pt on improvement; last.pt + last_training_state.pt
    (optimizer, scaler, early stopping, scheduler states)
    every save_period epochs and at the end of training.
    Saves metrics.npy alongside the 2 last pt files."""

    def __init__(self, run_dir: str, save_period: int = 0):
        self.weights_dir = Path(run_dir) / "weights"
        self.run_dir = Path(run_dir)
        # 0 = only best, N = also save the 2 last pt files and metrics.npy every N epochs
        self.save_period = save_period
        self.early_stopping_state = None

    def _save_last(self, epoch: int, model, optimizer, scaler, scheduler, metrics_history) -> None:
        """Save last.pt and last_training_state.pt (optimizer, scaler, scheduler states).
        Save metrics.npy alongside the 2 last pt files."""
        from detection.checkpoint import save_model_checkpoint, save_training_state_checkpoint
        # metrics_history =
        # [ { "train": {"loss": ..., "loss_ce": ..., "loss_bbox": ..., "loss_giou": ..., "class_error":..., "cardinality_error":... },
        # "val": {"loss": ..., "loss_ce": ..., "loss_bbox": ..., "loss_giou": ..., "class_error":..., "cardinality_error":... },
        # "epoch": ... },
        # ... ]
        np.save(self.run_dir / "metrics.npy", metrics_history, allow_pickle=True)
        save_model_checkpoint(path=str(self.weights_dir / "last.pt"), model=model, epoch=epoch)
        save_training_state_checkpoint(
            path=str(self.run_dir / "last_training_state.pt"),
            epoch=epoch,
            optimizer_state_dict=optimizer.state_dict(),
            scaler_state_dict=scaler.state_dict(),
            scheduler_state_dict=scheduler.state_dict() if scheduler is not None else None,
            early_stopping_state=self.early_stopping_state,
        )

    def step(self, epoch: int, model, optimizer, scaler, scheduler, metrics_history, is_best: bool) -> None:
        """Saves best.pt on improvement; last.pt + last_training_state.pt (optimizer, scaler, scheduler states)
        every save_period epochs. Saves metrics.npy alongside the 2 last pt files."""
        if is_best:
            from detection.checkpoint import save_model_checkpoint

            save_model_checkpoint(path=str(self.weights_dir / "best.pt"), model=model)

        if self.save_period > 0 and epoch % self.save_period == 0:
            self._save_last(epoch, model, optimizer, scaler, scheduler, metrics_history)

    def save_final(self, epoch: int, model, optimizer, scaler, scheduler, metrics_history) -> None:
        """Always called at end of training (normal completion).
        Save last.pt and last_training_state.pt (optimizer, scaler, scheduler states).
        Save metrics.npy alongside the 2 last pt files."""
        self._save_last(epoch, model, optimizer, scaler, scheduler, metrics_history)
