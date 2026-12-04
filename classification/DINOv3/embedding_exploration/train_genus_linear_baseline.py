"""Train and evaluate a flat genus classifier on frozen DINOv3 CLS features.

This is the minimal baseline:

    frozen DINOv3 CLS -> Linear(embedding_dim, num_genera) -> CrossEntropy

The evaluation reports conventional genus metrics and decomposes every error
according to the deepest correct taxonomic ancestor.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter


TAXONOMY_FIELDS = ("phylum", "taxonomic_class", "order", "family", "genus")
ERROR_CATEGORIES = (
    "correct_genus",
    "wrong_genus_same_family",
    "wrong_family_same_order",
    "wrong_order_same_class",
    "wrong_class_same_phylum",
    "different_phylum",
)

REPO_ROOT = Path(__file__).resolve().parents[3]
RESULTS_ROOT = REPO_ROOT / "results" / "classification"
DEFAULT_TRAIN_ARTIFACTS = RESULTS_ROOT / "dinov3_embeddings_mars2026_train"
DEFAULT_VAL_ARTIFACTS = RESULTS_ROOT / "dinov3_embeddings_mars2026_val"
DEFAULT_TEST_ARTIFACTS = RESULTS_ROOT / "dinov3_embeddings_mars2026_test"
DEFAULT_RUNS_DIR = RESULTS_ROOT / "dinov3_genus_linear_baseline"


@dataclass(frozen=True)
class Config:
    train_artifacts: str
    val_artifacts: str
    test_artifacts: str
    output_dir: str
    epochs: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    patience: int
    min_delta: float
    seed: int
    device: str
    num_workers: int


class EmbeddingDataset(Dataset):
    def __init__(self, embeddings: np.ndarray, targets: np.ndarray):
        self.embeddings = embeddings
        self.targets = targets

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        embedding = torch.from_numpy(
            np.array(self.embeddings[index], dtype=np.float32, copy=True)
        )
        target = torch.tensor(int(self.targets[index]), dtype=torch.long)
        return embedding, target


@dataclass
class SplitArtifacts:
    name: str
    directory: Path
    embeddings: np.ndarray
    metadata: list[dict[str, str]]
    run_config: dict[str, Any]

    @property
    def labels(self) -> list[str]:
        return [row["genus_label"] for row in self.metadata]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a Linear + CE genus baseline on frozen DINOv3 embeddings."
    )
    parser.add_argument("--train-artifacts", type=Path, default=DEFAULT_TRAIN_ARTIFACTS)
    parser.add_argument("--val-artifacts", type=Path, default=DEFAULT_VAL_ARTIFACTS)
    parser.add_argument("--test-artifacts", type=Path, default=DEFAULT_TEST_ARTIFACTS)
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-2)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, ...")
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_write_json(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def load_split(name: str, directory: Path) -> SplitArtifacts:
    directory = directory.expanduser().resolve()
    embeddings_path = directory / "embeddings.npy"
    metadata_path = directory / "metadata.csv"
    run_config_path = directory / "run_config.json"
    if not embeddings_path.is_file():
        raise FileNotFoundError(f"Missing {name} embeddings: {embeddings_path}")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Missing {name} metadata: {metadata_path}")
    if not run_config_path.is_file():
        raise FileNotFoundError(f"Missing {name} extraction config: {run_config_path}")

    embeddings = np.load(embeddings_path, mmap_mode="r")
    with metadata_path.open("r", encoding="utf-8", newline="") as stream:
        metadata = list(csv.DictReader(stream))
    run_config = json.loads(run_config_path.read_text(encoding="utf-8"))

    if embeddings.ndim != 2:
        raise ValueError(f"{name}: expected a 2D matrix, got {embeddings.shape}")
    if len(metadata) != embeddings.shape[0]:
        raise ValueError(
            f"{name}: {len(metadata)} metadata rows for {embeddings.shape[0]} embeddings"
        )
    indices = [int(row["row_index"]) for row in metadata]
    if indices != list(range(len(metadata))):
        raise ValueError(f"{name}: row_index is not contiguous and ordered")
    required_fields = {"filepath", "genus_label", *TAXONOMY_FIELDS}
    missing_fields = required_fields - set(metadata[0])
    if missing_fields:
        raise ValueError(f"{name}: missing metadata fields {sorted(missing_fields)}")
    if not np.isfinite(embeddings).all():
        raise ValueError(f"{name}: embeddings contain non-finite values")

    return SplitArtifacts(name, directory, embeddings, metadata, run_config)


def build_taxonomy(
    splits: list[SplitArtifacts],
) -> tuple[list[str], dict[str, int], dict[str, dict[str, str]]]:
    train_labels = sorted(set(splits[0].labels))
    class_to_idx = {label: index for index, label in enumerate(train_labels)}
    taxonomy: dict[str, dict[str, str]] = {}

    for split in splits:
        unknown = sorted(set(split.labels) - set(train_labels))
        if unknown:
            raise ValueError(f"{split.name}: genera absent from train: {unknown}")
        for row in split.metadata:
            label = row["genus_label"]
            path = {field: row[field] for field in TAXONOMY_FIELDS}
            previous = taxonomy.setdefault(label, path)
            if previous != path:
                raise ValueError(f"Inconsistent taxonomy for genus label {label}")

    return train_labels, class_to_idx, taxonomy


def encode_targets(split: SplitArtifacts, class_to_idx: dict[str, int]) -> np.ndarray:
    return np.asarray([class_to_idx[label] for label in split.labels], dtype=np.int64)


def make_loader(
    split: SplitArtifacts,
    targets: np.ndarray,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
) -> DataLoader:
    return DataLoader(
        EmbeddingDataset(split.embeddings, targets),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    total = 0
    for embeddings, targets in loader:
        embeddings = embeddings.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(embeddings), targets)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item()) * len(targets)
        total += len(targets)
    return total_loss / max(total, 1)


@torch.inference_mode()
def predict(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    total = 0
    true_parts: list[np.ndarray] = []
    pred_parts: list[np.ndarray] = []
    confidence_parts: list[np.ndarray] = []

    for embeddings, targets in loader:
        embeddings = embeddings.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(embeddings)
        loss = criterion(logits, targets)
        probabilities = torch.softmax(logits, dim=1)
        confidence, predictions = probabilities.max(dim=1)

        total_loss += float(loss.item()) * len(targets)
        total += len(targets)
        true_parts.append(targets.cpu().numpy())
        pred_parts.append(predictions.cpu().numpy())
        confidence_parts.append(confidence.cpu().numpy())

    return (
        total_loss / max(total, 1),
        np.concatenate(true_parts),
        np.concatenate(pred_parts),
        np.concatenate(confidence_parts),
    )


def flat_metrics(y_true: np.ndarray, y_pred: np.ndarray, loss: float) -> dict[str, float]:
    return {
        "loss": float(loss),
        "genus_accuracy": float(accuracy_score(y_true, y_pred)),
        "genus_macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "genus_balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }


def classify_error(true_path: dict[str, str], pred_path: dict[str, str]) -> str:
    if true_path["genus"] == pred_path["genus"] and true_path == pred_path:
        return "correct_genus"
    if true_path["family"] == pred_path["family"]:
        return "wrong_genus_same_family"
    if true_path["order"] == pred_path["order"]:
        return "wrong_family_same_order"
    if true_path["taxonomic_class"] == pred_path["taxonomic_class"]:
        return "wrong_order_same_class"
    if true_path["phylum"] == pred_path["phylum"]:
        return "wrong_class_same_phylum"
    return "different_phylum"


def taxonomic_distance(true_path: dict[str, str], pred_path: dict[str, str]) -> int:
    common_prefix = 0
    for field in TAXONOMY_FIELDS:
        if true_path[field] != pred_path[field]:
            break
        common_prefix += 1
    return 2 * (len(TAXONOMY_FIELDS) - common_prefix)


def hierarchy_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: list[str],
    taxonomy: dict[str, dict[str, str]],
) -> tuple[dict[str, Any], list[str], list[int]]:
    categories: list[str] = []
    distances: list[int] = []
    level_correct = {field: 0 for field in TAXONOMY_FIELDS}
    counts = {category: 0 for category in ERROR_CATEGORIES}

    for true_index, pred_index in zip(y_true.tolist(), y_pred.tolist()):
        true_path = taxonomy[classes[true_index]]
        pred_path = taxonomy[classes[pred_index]]
        for field in TAXONOMY_FIELDS:
            level_correct[field] += int(true_path[field] == pred_path[field])
        category = classify_error(true_path, pred_path)
        distance = taxonomic_distance(true_path, pred_path)
        categories.append(category)
        distances.append(distance)
        counts[category] += 1

    total = len(y_true)
    errors = total - counts["correct_genus"]
    metrics: dict[str, Any] = {
        "accuracy_by_level": {
            field: level_correct[field] / max(total, 1) for field in TAXONOMY_FIELDS
        },
        "exclusive_outcome_counts": counts,
        "exclusive_outcome_rates": {
            category: counts[category] / max(total, 1) for category in ERROR_CATEGORIES
        },
        "among_genus_errors": {
            category: counts[category] / max(errors, 1)
            for category in ERROR_CATEGORIES
            if category != "correct_genus"
        },
        "number_of_genus_errors": errors,
        "mean_taxonomic_distance_all": float(np.mean(distances)),
        "mean_taxonomic_distance_errors": (
            float(np.mean([distance for distance in distances if distance > 0]))
            if errors
            else 0.0
        ),
    }
    return metrics, categories, distances


def save_predictions(
    path: Path,
    split: SplitArtifacts,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    confidence: np.ndarray,
    classes: list[str],
    taxonomy: dict[str, dict[str, str]],
    categories: list[str],
    distances: list[int],
) -> None:
    header = [
        "filepath",
        "true_genus_label",
        "pred_genus_label",
        "confidence",
        "error_category",
        "taxonomic_distance",
    ]
    for field in TAXONOMY_FIELDS:
        header.extend((f"true_{field}", f"pred_{field}"))

    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=header)
        writer.writeheader()
        for row, true_index, pred_index, conf, category, distance in zip(
            split.metadata,
            y_true.tolist(),
            y_pred.tolist(),
            confidence.tolist(),
            categories,
            distances,
        ):
            true_label = classes[true_index]
            pred_label = classes[pred_index]
            output = {
                "filepath": row["filepath"],
                "true_genus_label": true_label,
                "pred_genus_label": pred_label,
                "confidence": f"{conf:.8f}",
                "error_category": category,
                "taxonomic_distance": distance,
            }
            for field in TAXONOMY_FIELDS:
                output[f"true_{field}"] = taxonomy[true_label][field]
                output[f"pred_{field}"] = taxonomy[pred_label][field]
            writer.writerow(output)


def plot_training_history(path: Path, history: list[dict[str, float]]) -> None:
    import matplotlib.pyplot as plt

    epochs = [int(row["epoch"]) for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="train")
    axes[0].plot(epochs, [row["val_loss"] for row in history], label="validation")
    axes[0].set_title("Cross-entropy")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[1].plot(epochs, [row["val_accuracy"] for row in history], label="accuracy")
    axes[1].plot(epochs, [row["val_macro_f1"] for row in history], label="macro-F1")
    axes[1].set_title("Validation genus metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_hierarchy_outcomes(path: Path, metrics: dict[str, Any]) -> None:
    import matplotlib.pyplot as plt

    labels = [
        "Correct genus",
        "Wrong genus\nsame family",
        "Wrong family\nsame order",
        "Wrong order\nsame class",
        "Wrong class\nsame phylum",
        "Different phylum",
    ]
    rates = [metrics["exclusive_outcome_rates"][key] for key in ERROR_CATEGORIES]
    figure, axis = plt.subplots(figsize=(10, 4.5))
    bars = axis.bar(labels, rates)
    axis.set_ylabel("Proportion of test images")
    axis.set_ylim(0, max(rates) * 1.18 if max(rates) else 1)
    axis.set_title("Genus prediction outcomes by taxonomic severity")
    axis.bar_label(bars, labels=[f"{100 * value:.1f}%" for value in rates], padding=3)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def main() -> None:
    args = parse_args()
    if min(args.epochs, args.batch_size, args.patience) <= 0:
        raise ValueError("epochs, batch-size and patience must be strictly positive")

    set_seed(args.seed)
    device = resolve_device(args.device)
    run_dir = args.runs_dir.expanduser().resolve() / time.strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=False)
    writer = SummaryWriter(str(run_dir / "tb"))

    config = Config(
        train_artifacts=str(args.train_artifacts.expanduser().resolve()),
        val_artifacts=str(args.val_artifacts.expanduser().resolve()),
        test_artifacts=str(args.test_artifacts.expanduser().resolve()),
        output_dir=str(run_dir),
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        patience=args.patience,
        min_delta=args.min_delta,
        seed=args.seed,
        device=str(device),
        num_workers=args.num_workers,
    )
    atomic_write_json(run_dir / "config.json", asdict(config))

    train_split = load_split("train", args.train_artifacts)
    val_split = load_split("val", args.val_artifacts)
    test_split = load_split("test", args.test_artifacts)
    splits = [train_split, val_split, test_split]
    extraction_keys = (
        "model_id",
        "embedding_source",
        "l2_normalized",
        "taxonomy_fields",
    )
    extraction_signature = {
        key: train_split.run_config.get(key) for key in extraction_keys
    }
    for split in splits[1:]:
        candidate = {key: split.run_config.get(key) for key in extraction_keys}
        if candidate != extraction_signature:
            raise ValueError(
                f"{split.name}: extraction configuration differs from train: "
                f"{candidate} != {extraction_signature}"
            )
    dimensions = {split.embeddings.shape[1] for split in splits}
    if len(dimensions) != 1:
        raise ValueError(f"Embedding dimensions differ between splits: {dimensions}")
    embedding_dimension = dimensions.pop()

    classes, class_to_idx, taxonomy = build_taxonomy(splits)
    atomic_write_json(run_dir / "class_to_idx.json", class_to_idx)
    atomic_write_json(run_dir / "taxonomy.json", taxonomy)
    print(
        f"Loaded train={len(train_split.metadata):,}, val={len(val_split.metadata):,}, "
        f"test={len(test_split.metadata):,}; genera={len(classes)}, "
        f"embedding_dim={embedding_dimension}"
    )
    print(f"Device: {device}")

    targets = {split.name: encode_targets(split, class_to_idx) for split in splits}
    loaders = {
        split.name: make_loader(
            split,
            targets[split.name],
            args.batch_size,
            shuffle=(split.name == "train"),
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
        )
        for split in splits
    }

    model = nn.Linear(embedding_dimension, len(classes)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )

    history: list[dict[str, float]] = []
    best_macro_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    checkpoint_path = run_dir / "best.pt"

    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(model, loaders["train"], optimizer, criterion, device)
        val_loss, val_true, val_pred, _ = predict(
            model, loaders["val"], criterion, device
        )
        val_values = flat_metrics(val_true, val_pred, val_loss)
        row = {
            "epoch": float(epoch),
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_accuracy": val_values["genus_accuracy"],
            "val_macro_f1": val_values["genus_macro_f1"],
            "val_balanced_accuracy": val_values["genus_balanced_accuracy"],
        }
        history.append(row)
        for key, value in row.items():
            if key != "epoch":
                writer.add_scalar(key, value, epoch)
        print(
            f"Epoch {epoch:03d} | train CE={train_loss:.4f} | val CE={val_loss:.4f} "
            f"| acc={val_values['genus_accuracy']:.4f} "
            f"| macro-F1={val_values['genus_macro_f1']:.4f}"
        )

        macro_improved = val_values["genus_macro_f1"] > best_macro_f1 + args.min_delta
        tie_broken_by_loss = (
            abs(val_values["genus_macro_f1"] - best_macro_f1) <= args.min_delta
            and val_loss < best_val_loss
        )
        if macro_improved or tie_broken_by_loss:
            best_macro_f1 = val_values["genus_macro_f1"]
            best_val_loss = val_loss
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "epoch": epoch,
                    "embedding_dimension": embedding_dimension,
                    "classes": classes,
                    "class_to_idx": class_to_idx,
                    "taxonomy": taxonomy,
                    "config": asdict(config),
                    "val_metrics": val_values,
                },
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= args.patience:
            print(f"Early stopping after {epoch} epochs")
            break

    atomic_write_json(run_dir / "history.json", history)
    plot_training_history(run_dir / "training_history.png", history)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    test_loss, y_true, y_pred, confidence = predict(
        model, loaders["test"], criterion, device
    )
    test_flat = flat_metrics(y_true, y_pred, test_loss)
    test_hierarchy, categories, distances = hierarchy_metrics(
        y_true, y_pred, classes, taxonomy
    )
    metrics = {
        "baseline": "frozen_dinov3_cls_plus_linear_head_plus_unweighted_ce",
        "dino_extraction": extraction_signature,
        "best_epoch": best_epoch,
        "best_validation_macro_f1": best_macro_f1,
        "number_of_test_images": len(test_split.metadata),
        "number_of_genera": len(classes),
        "test": {**test_flat, "hierarchy": test_hierarchy},
    }
    atomic_write_json(run_dir / "metrics.json", metrics)

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(classes))),
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    atomic_write_json(run_dir / "classification_report.json", report)
    np.save(
        run_dir / "confusion_matrix.npy",
        confusion_matrix(y_true, y_pred, labels=list(range(len(classes)))),
    )
    save_predictions(
        run_dir / "predictions.csv",
        test_split,
        y_true,
        y_pred,
        confidence,
        classes,
        taxonomy,
        categories,
        distances,
    )
    plot_hierarchy_outcomes(run_dir / "hierarchy_outcomes.png", test_hierarchy)

    writer.add_scalar("test/genus_accuracy", test_flat["genus_accuracy"], 0)
    writer.add_scalar("test/genus_macro_f1", test_flat["genus_macro_f1"], 0)
    for field, value in test_hierarchy["accuracy_by_level"].items():
        writer.add_scalar(f"test/accuracy_{field}", value, 0)
    writer.close()

    print("\nTest results")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"\nArtifacts: {run_dir}")


if __name__ == "__main__":
    main()
