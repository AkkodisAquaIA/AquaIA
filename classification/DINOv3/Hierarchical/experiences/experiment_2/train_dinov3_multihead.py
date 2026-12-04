#!/usr/bin/env python3
"""Expérience 2 : cinq têtes taxonomiques sur un DINOv3 partagé."""

from __future__ import annotations

import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from functools import partial
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision.datasets import ImageFolder
from transformers import AutoImageProcessor, AutoModel

DINO_DIR = Path(__file__).resolve().parents[3]
REPO = DINO_DIR.parent.parent
sys.path.insert(0, str(DINO_DIR))

from common_dinov3 import freeze_all, get_env_info, set_seed, unfreeze_last_n_blocks, write_json  # noqa: E402
from infer_dinov3_padding import preprocess_image  # noqa: E402
from losses import FocalLoss  # noqa: E402

RANKS = ("embranchement", "classe", "ordre", "famille", "genre")


@dataclass
class Config:
    data_dir: str = field(default_factory=lambda: os.environ.get("DATA_DIR", str(REPO / "datasets/CLASSIFICATION/AG_dataset_genus_09-29_splited")))
    run_dir: str = field(default_factory=lambda: os.environ.get("RUN_DIR", str(REPO / "results/classification/experiment_2")))
    epochs: int = field(default_factory=lambda: int(os.environ.get("EPOCHS", "50")))
    unfreeze: int = field(default_factory=lambda: int(os.environ.get("UNFREEZE", "1")))
    early_patience: int = field(default_factory=lambda: int(os.environ.get("EARLY_PATIENCE", "6")))
    model_id: str = "facebook/dinov3-vits16-pretrain-lvd1689m"
    batch_size: int = 32
    num_workers: int = 4
    seed: int = 42
    lr_head: float = 1e-3
    lr_backbone: float = 3e-5
    weight_decay: float = 0.05
    dropout: float = 0.0
    focal_gamma: float = 0.5
    early_min_delta: float = 1e-5


def build_taxonomy(genre_labels: list[str]) -> tuple[dict[str, list[str]], torch.Tensor]:
    """Chaque ligne renvoie les cinq cibles de l'ID genre d'ImageFolder."""
    paths = [label.split("_") for label in genre_labels]
    if not paths or any(len(path) != len(RANKS) or any(not part.strip() for part in path) for path in paths):
        raise ValueError("Chaque dossier du train doit contenir exactement cinq rangs taxonomiques.")
    keys = {rank: ["/".join(path[:depth]) for path in paths] for depth, rank in enumerate(RANKS, start=1)}
    vocabularies = {rank: sorted(set(labels)) for rank, labels in keys.items()}
    vocabularies["genre"] = keys["genre"]  # conserver les indices d'ImageFolder
    ids = {rank: {label: idx for idx, label in enumerate(labels)} for rank, labels in vocabularies.items()}
    targets = torch.tensor([[ids[rank][keys[rank][row]] for rank in RANKS] for row in range(len(paths))], dtype=torch.long)
    return vocabularies, targets


def focal_alpha(targets: torch.Tensor, num_classes: int) -> torch.Tensor:
    """Reprend la pondération inverse racine de l'expérience 1."""
    counts = torch.bincount(targets, minlength=num_classes).float()
    if (counts == 0).any():
        raise ValueError("Le vocabulaire d'entraînement contient une classe sans image.")
    weights = (counts / counts.sum() + 1e-8).rsqrt()
    weights = (weights / weights.mean()).clamp(max=5.0)
    return weights / weights.mean()


class MultiHeadDinoV3(nn.Module):
    def __init__(self, backbone: nn.Module, head_sizes: dict[str, int], dropout: float = 0.0):
        super().__init__()
        self.backbone = backbone
        self.dropout = nn.Dropout(dropout) if dropout else nn.Identity()
        hidden_size = backbone.config.hidden_size
        self.heads = nn.ModuleDict({rank: nn.Linear(hidden_size, head_sizes[rank]) for rank in RANKS})

    def forward(self, pixel_values: torch.Tensor) -> dict[str, torch.Tensor]:
        output = self.backbone(pixel_values=pixel_values)
        features = getattr(output, "pooler_output", None)
        if features is None:
            features = output.last_hidden_state[:, 0, :]
        features = self.dropout(features)
        return {rank: head(features) for rank, head in self.heads.items()}


def run_epoch(model, loader, criteria, head_sizes, device, *, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    loss_sums = torch.zeros(len(RANKS), device=device)
    all_targets, all_predictions = [], []

    with torch.set_grad_enabled(training):
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            # Comme dans l'expérience 1 : AMP en entraînement, FP32 en validation.
            with torch.autocast(device_type=device.type, enabled=training and device.type == "cuda"):
                logits = model(images)
                losses = torch.stack([criteria[rank](logits[rank], targets[:, col]) for col, rank in enumerate(RANKS)])
                loss = losses.mean()
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            loss_sums += losses.detach() * targets.size(0)
            all_targets.append(targets)
            all_predictions.append(torch.stack([logits[rank].detach().argmax(dim=1) for rank in RANKS], dim=1))

    targets = torch.cat(all_targets).cpu()
    predictions = torch.cat(all_predictions).cpu()
    correct = predictions.eq(targets)
    losses = (loss_sums / len(targets)).tolist()
    metrics = {}
    for col, rank in enumerate(RANKS):
        support = torch.bincount(targets[:, col], minlength=head_sizes[rank])
        hits = torch.bincount(targets[correct[:, col], col], minlength=head_sizes[rank])
        present = support.gt(0)
        metrics[rank] = {
            "loss": losses[col],
            "acc": correct[:, col].float().mean().item(),
            "balanced_acc": (hits[present] / support[present]).mean().item(),
        }
    return sum(losses) / len(RANKS), metrics


def save_checkpoint(path: Path, payload: dict) -> None:
    # Un arrêt pendant l'écriture laisse le précédent checkpoint intact.
    pending = path.with_suffix(".pt.tmp")
    torch.save(payload, pending)
    pending.replace(path)


def main() -> None:
    cfg = Config()
    if cfg.epochs < 1 or cfg.early_patience < 1 or cfg.unfreeze < 0:
        raise ValueError("EPOCHS et EARLY_PATIENCE doivent être positifs, UNFREEZE doit être positif ou nul.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA indisponible : vérifie le GPU dans le terminal qui lance le run.")
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN doit être défini dans le terminal pour accéder à DINOv3.")

    device = torch.device("cuda")
    set_seed(cfg.seed)
    data_dir = Path(cfg.data_dir).expanduser().resolve()
    train_ds = ImageFolder(data_dir / "train")
    val_ds = ImageFolder(data_dir / "val", allow_empty=True)
    if train_ds.class_to_idx != val_ds.class_to_idx or not val_ds.samples:
        raise ValueError("La validation doit utiliser les mêmes dossiers de classes que le train et contenir des images.")

    vocabularies, targets_by_genre = build_taxonomy(train_ds.classes)
    head_sizes = {rank: len(labels) for rank, labels in vocabularies.items()}
    train_targets = targets_by_genre[train_ds.targets]
    alphas = {rank: focal_alpha(train_targets[:, col], head_sizes[rank]) for col, rank in enumerate(RANKS)}
    criteria = {rank: FocalLoss(alpha=alpha, gamma=cfg.focal_gamma).to(device) for rank, alpha in alphas.items()}

    processor = AutoImageProcessor.from_pretrained(cfg.model_id, token=token)
    transform = partial(preprocess_image, processor=processor)
    for dataset in (train_ds, val_ds):
        dataset.transform = transform
        dataset.target_transform = targets_by_genre.__getitem__
    loader_args = dict(batch_size=cfg.batch_size, num_workers=cfg.num_workers, pin_memory=True)
    train_loader = DataLoader(train_ds, shuffle=True, **loader_args)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_args)

    backbone = AutoModel.from_pretrained(cfg.model_id, token=token)
    model = MultiHeadDinoV3(backbone, head_sizes, dropout=cfg.dropout).to(device)
    freeze_all(backbone)
    if cfg.unfreeze and not unfreeze_last_n_blocks(backbone, cfg.unfreeze):
        raise RuntimeError("Aucun bloc DINOv3 n'a été dégelé.")
    backbone_params = [param for param in backbone.parameters() if param.requires_grad]
    groups = [{"params": backbone_params, "lr": cfg.lr_backbone}] if backbone_params else []
    groups.append({"params": model.heads.parameters(), "lr": cfg.lr_head})
    optimizer = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    scaler = torch.amp.GradScaler("cuda")

    run_dir = Path(cfg.run_dir).expanduser().resolve() / time.strftime("%Y%m%d-%H%M%S")
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=False)
    settings = asdict(cfg)
    env = get_env_info()
    taxonomy = {"ranks": list(RANKS), "vocabularies": vocabularies, "class_to_idx": train_ds.class_to_idx, "targets_by_genre": targets_by_genre.tolist()}
    write_json(run_dir / "config.json", {"config": settings, "env": env, "head_sizes": head_sizes})
    write_json(run_dir / "taxonomy.json", taxonomy)
    print(f"[INFO] {torch.cuda.get_device_name(0)} | tailles des têtes : {head_sizes}")
    print(f"[INFO] train={len(train_ds)} val={len(val_ds)} | répertoire : {run_dir}")

    best_loss, best_epoch, patience = math.inf, None, 0
    best_val, last_epoch = None, 0
    with SummaryWriter(log_dir=str(run_dir / "tb")) as writer:
        writer.add_text("run/config", json.dumps(settings, indent=2))
        try:
            for epoch in range(1, cfg.epochs + 1):
                train_loss, train = run_epoch(model, train_loader, criteria, head_sizes, device, optimizer=optimizer, scaler=scaler)
                val_loss, val = run_epoch(model, val_loader, criteria, head_sizes, device)
                genre_loss = val["genre"]["loss"]
                if not math.isfinite(genre_loss):
                    raise RuntimeError(f"Loss de validation genre non finie à l'époque {epoch}.")
                for split, aggregate, metrics in (("train", train_loss, train), ("val", val_loss, val)):
                    writer.add_scalar(f"loss/{split}/mean", aggregate, epoch)
                    for rank, values in metrics.items():
                        for metric, value in values.items():
                            writer.add_scalar(f"{metric}/{split}/{rank}", value, epoch)
                for index, group in enumerate(optimizer.param_groups):
                    writer.add_scalar(f"lr/group_{index}", group["lr"], epoch)
                val_acc = " ".join(f"{rank}={values['acc']:.2%}" for rank, values in val.items())
                print(f"[E{epoch:02d}] train_loss={train_loss:.4f} val_loss_genre={genre_loss:.5f} | {val_acc}")

                improved = genre_loss < best_loss - cfg.early_min_delta
                scheduler.step()
                payload = {
                    "epoch": epoch,
                    "state_dict": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                    "config": settings,
                    "taxonomy": taxonomy,
                    "focal_alpha_resolved": alphas,
                    "val_metrics": val,
                }
                save_checkpoint(ckpt_dir / "last.pt", payload)
                last_epoch = epoch
                if improved:
                    save_checkpoint(ckpt_dir / "best.pt", payload)
                    best_loss, best_epoch, best_val, patience = genre_loss, epoch, val, 0
                    print("[INFO] best.pt mis à jour sur la loss de validation genre.")
                else:
                    patience += 1
                    print(f"[INFO] Pas d'amélioration de la loss genre ({patience}/{cfg.early_patience}).")
                writer.flush()
                if patience >= cfg.early_patience:
                    print("[EARLY STOPPING]")
                    break
        finally:
            write_json(
                run_dir / "results_trainval.json",
                {"best_epoch": best_epoch, "last_epoch": last_epoch, "best_val_metrics": best_val},
            )

    print(f"[DONE] {run_dir}")


if __name__ == "__main__":
    main()
