"""Extract normalized DINOv3 CLS embeddings from the classification train set.

The script deliberately separates dataset discovery from model inference. Use
``--dry-run`` to validate every path and taxonomic folder without loading
DINOv3 or touching the output directory.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


TAXONOMY_FIELDS = (
    "phylum",
    "taxonomic_class",
    "order",
    "family",
    "genus",
)
SOURCE_FOLDER_COMPONENTS = 6
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
MODEL_ID = "facebook/dinov3-vits16-pretrain-lvd1689m"

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TRAIN_DIR = (
    REPO_ROOT
    / "datasets"
    / "CLASSIFICATION"
    / "AQUA-IA_dataset_mars2026_splited"
    / "train"
)
DEFAULT_OUTPUT_DIR = (
    REPO_ROOT / "results" / "classification" / "dinov3_embeddings_mars2026_train"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract DINOv3 CLS embeddings and aligned taxonomy metadata."
    )
    parser.add_argument("--train-dir", type=Path, default=DEFAULT_TRAIN_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--device",
        default="cuda",
        help="PyTorch device. Defaults to CUDA and fails rather than silently using a slow CPU.",
    )
    parser.add_argument(
        "--dtype",
        choices=("auto", "float32", "float16", "bfloat16"),
        default="auto",
        help="Autocast dtype used during inference.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only validate paths/taxonomy and print statistics; do not load DINOv3.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an interrupted extraction whose dataset/config fingerprint matches.",
    )
    return parser.parse_args()


def parse_taxonomy(folder_name: str) -> dict[str, str]:
    parts = folder_name.split("_")
    if len(parts) != SOURCE_FOLDER_COMPONENTS:
        raise ValueError(
            f"Expected {SOURCE_FOLDER_COMPONENTS} underscore-separated folder components, "
            f"got {len(parts)} in folder {folder_name!r}"
        )
    if any(not value.strip() for value in parts):
        raise ValueError(f"Empty taxonomy component in folder {folder_name!r}")
    # The source folders contain a sixth species component. This experiment
    # deliberately stops at genus, so that final component is not exported.
    return dict(zip(TAXONOMY_FIELDS, parts[: len(TAXONOMY_FIELDS)], strict=True))


def discover_images(train_dir: Path) -> list[dict[str, Any]]:
    train_dir = train_dir.expanduser().resolve()
    if not train_dir.is_dir():
        raise FileNotFoundError(f"Train directory does not exist: {train_dir}")

    class_dirs = sorted(path for path in train_dir.iterdir() if path.is_dir())
    if not class_dirs:
        raise ValueError(f"No class folders found in {train_dir}")

    rows: list[dict[str, Any]] = []
    for class_dir in class_dirs:
        taxonomy = parse_taxonomy(class_dir.name)
        files = sorted(
            path
            for path in class_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        for path in files:
            relative_path = path.relative_to(train_dir)
            if len(relative_path.parts) != 2:
                raise ValueError(
                    "Images must be directly inside their taxonomy folder; "
                    f"found nested path {relative_path}"
                )
            row = {
                "row_index": len(rows),
                "filepath": str(path.resolve()),
                "relative_filepath": relative_path.as_posix(),
                "filename": path.name,
                "split": train_dir.name,
                # A hierarchical identifier avoids merging placeholder genera
                # such as "Genus" that occur under different families.
                "genus_label": "_".join(taxonomy[field] for field in TAXONOMY_FIELDS),
                "taxonomic_path": "/".join(taxonomy[field] for field in TAXONOMY_FIELDS),
                **taxonomy,
            }
            rows.append(row)

    if not rows:
        raise ValueError(f"No supported image found in {train_dir}")
    return rows


def dataset_fingerprint(rows: Iterable[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for row in rows:
        path = Path(row["filepath"])
        stat = path.stat()
        digest.update(row["relative_filepath"].encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(stat.st_size).encode("ascii"))
        digest.update(b"\0")
        digest.update(str(stat.st_mtime_ns).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def print_dataset_summary(rows: list[dict[str, Any]], train_dir: Path) -> None:
    print(f"Train directory : {train_dir.resolve()}")
    print(f"Images          : {len(rows):,}")
    for field in TAXONOMY_FIELDS:
        values = {row[field] for row in rows}
        print(f"{field:16}: {len(values):,} distinct values")

    counts = Counter(row["genus_label"] for row in rows)
    smallest = sorted(counts.items(), key=lambda item: (item[1], item[0]))[:5]
    largest = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:5]
    print("Smallest classes : " + ", ".join(f"{name}={count}" for name, count in smallest))
    print("Largest classes  : " + ", ".join(f"{name}={count}" for name, count in largest))


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def write_metadata(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = list(rows[0].keys())
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def resolve_autocast_dtype(torch_module: Any, device: Any, requested: str) -> Any:
    if requested == "float32":
        return None
    if requested == "float16":
        return torch_module.float16
    if requested == "bfloat16":
        return torch_module.bfloat16
    if device.type != "cuda":
        return None
    if torch_module.cuda.is_bf16_supported():
        return torch_module.bfloat16
    return torch_module.float16


def load_rgb_images(paths: list[str]) -> list[Any]:
    from PIL import Image, ImageOps

    images = []
    for value in paths:
        path = Path(value)
        try:
            with Image.open(path) as image:
                images.append(ImageOps.exif_transpose(image).convert("RGB"))
        except Exception as error:
            raise RuntimeError(f"Could not decode image {path}: {error}") from error
    return images


def extract_embeddings(args: argparse.Namespace, rows: list[dict[str, Any]]) -> None:
    import numpy as np
    import torch
    import torch.nn.functional as functional
    from transformers import AutoImageProcessor, AutoModel

    if args.batch_size <= 0:
        raise ValueError("--batch-size must be strictly positive")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = output_dir / "metadata.csv"
    final_embeddings_path = output_dir / "embeddings.npy"
    partial_embeddings_path = output_dir / "embeddings.partial.npy"
    config_path = output_dir / "run_config.json"
    progress_path = output_dir / "progress.json"

    fingerprint = dataset_fingerprint(rows)
    requested_config = {
        "model_id": args.model_id,
        "embedding_source": "last_hidden_state[:, 0, :]",
        "l2_normalized": True,
        "number_of_images": len(rows),
        "dataset_fingerprint": fingerprint,
        "train_dir": str(args.train_dir.expanduser().resolve()),
        "taxonomy_fields": list(TAXONOMY_FIELDS),
    }

    if final_embeddings_path.exists():
        raise FileExistsError(
            f"Completed embeddings already exist: {final_embeddings_path}. "
            "Use another --output-dir if a new extraction is desired."
        )

    next_index = 0
    if args.resume:
        required = (config_path, metadata_path, progress_path)
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError("Cannot resume; missing files: " + ", ".join(missing))
        previous_config = json.loads(config_path.read_text(encoding="utf-8"))
        comparable = {key: previous_config.get(key) for key in requested_config}
        if comparable != requested_config:
            raise ValueError(
                "Cannot resume because the dataset or extraction configuration changed"
            )
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        next_index = int(progress["next_index"])
        if next_index > 0 and not partial_embeddings_path.exists():
            raise FileNotFoundError(
                "Cannot resume processed batches because embeddings.partial.npy is missing"
            )
        print(f"Resuming at image {next_index:,}/{len(rows):,}")
    else:
        occupied = [
            path
            for path in (config_path, metadata_path, partial_embeddings_path, progress_path)
            if path.exists()
        ]
        if occupied:
            raise FileExistsError(
                "Partial extraction files already exist. Use --resume after checking them, "
                "or choose another --output-dir: " + ", ".join(map(str, occupied))
            )
        write_metadata(metadata_path, rows)
        atomic_write_json(config_path, requested_config)
        atomic_write_json(
            progress_path,
            {"status": "initializing", "next_index": 0, "number_of_images": len(rows)},
        )

    hf_token = os.environ.get("HF_TOKEN") or True
    print(f"Loading processor and model: {args.model_id}")
    processor = AutoImageProcessor.from_pretrained(args.model_id, token=hf_token)
    model = AutoModel.from_pretrained(args.model_id, token=hf_token).to(device).eval()
    hidden_size = int(model.config.hidden_size)
    autocast_dtype = resolve_autocast_dtype(torch, device, args.dtype)

    if args.resume and partial_embeddings_path.exists():
        embeddings = np.lib.format.open_memmap(partial_embeddings_path, mode="r+")
        if embeddings.shape != (len(rows), hidden_size):
            raise ValueError(
                f"Partial embeddings have shape {embeddings.shape}, expected "
                f"{(len(rows), hidden_size)}"
            )
    else:
        embeddings = np.lib.format.open_memmap(
            partial_embeddings_path,
            mode="w+",
            dtype=np.float32,
            shape=(len(rows), hidden_size),
        )
        requested_config["embedding_dimension"] = hidden_size
        requested_config["device"] = str(device)
        requested_config["autocast_dtype"] = (
            str(autocast_dtype).replace("torch.", "") if autocast_dtype is not None else "float32"
        )
        atomic_write_json(config_path, requested_config)

    started_at = time.monotonic()
    for start in range(next_index, len(rows), args.batch_size):
        end = min(start + args.batch_size, len(rows))
        images = load_rgb_images([row["filepath"] for row in rows[start:end]])
        inputs = processor(images=images, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device, non_blocking=True)

        with torch.inference_mode():
            if autocast_dtype is None:
                outputs = model(pixel_values=pixel_values)
            else:
                with torch.autocast(device_type=device.type, dtype=autocast_dtype):
                    outputs = model(pixel_values=pixel_values)
            batch_embeddings = outputs.last_hidden_state[:, 0, :]
            batch_embeddings = functional.normalize(batch_embeddings.float(), p=2, dim=1)

        embeddings[start:end] = batch_embeddings.cpu().numpy().astype(np.float32, copy=False)
        embeddings.flush()
        elapsed = max(time.monotonic() - started_at, 1e-9)
        processed_this_run = end - next_index
        rate = processed_this_run / elapsed
        eta_seconds = (len(rows) - end) / rate if rate else None
        atomic_write_json(
            progress_path,
            {
                "status": "running",
                "next_index": end,
                "number_of_images": len(rows),
                "images_per_second": rate,
                "eta_seconds": eta_seconds,
            },
        )
        print(
            f"[{end:>6,}/{len(rows):,}] {rate:,.1f} images/s "
            f"- ETA {eta_seconds / 60:,.1f} min"
        )

    if not np.isfinite(embeddings).all():
        raise ValueError("Non-finite values found in extracted embeddings")
    norms = np.linalg.norm(embeddings, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-4):
        raise ValueError(
            f"L2 normalization check failed: min norm={norms.min()}, max norm={norms.max()}"
        )

    del embeddings
    partial_embeddings_path.replace(final_embeddings_path)
    total_seconds = time.monotonic() - started_at
    atomic_write_json(
        progress_path,
        {
            "status": "complete",
            "next_index": len(rows),
            "number_of_images": len(rows),
            "elapsed_seconds_this_run": total_seconds,
            "embeddings_path": str(final_embeddings_path),
            "metadata_path": str(metadata_path),
        },
    )
    print(f"Embeddings saved: {final_embeddings_path}")
    print(f"Metadata saved  : {metadata_path}")


def main() -> None:
    args = parse_args()
    rows = discover_images(args.train_dir)
    print_dataset_summary(rows, args.train_dir)
    if args.dry_run:
        print("Dry run complete: DINOv3 was not loaded and no output was written.")
        return
    extract_embeddings(args, rows)


if __name__ == "__main__":
    main()
