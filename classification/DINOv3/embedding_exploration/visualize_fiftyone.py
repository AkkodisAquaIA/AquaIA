"""Import saved DINOv3 embeddings into FiftyOne and compute a 2D projection."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INPUT_DIR = (
    REPO_ROOT / "results" / "classification" / "dinov3_embeddings_mars2026_train"
)
DEFAULT_DATASET_NAME = "aquaia-mars2026-train-dinov3"
EMBEDDING_FIELD = "dinov3_embedding"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create or open a persistent FiftyOne embedding dataset."
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--dataset-name", default=DEFAULT_DATASET_NAME)
    parser.add_argument("--method", choices=("umap", "tsne", "pca"), default="umap")
    parser.add_argument("--brain-key", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--import-batch-size", type=int, default=500)
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Delete and recreate the named FiftyOne dataset.",
    )
    parser.add_argument(
        "--no-launch",
        action="store_true",
        help="Build the persistent dataset/projection without opening the App.",
    )
    return parser.parse_args()


def read_metadata(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"Metadata file is empty: {path}")
    expected_indices = list(range(len(rows)))
    actual_indices = [int(row["row_index"]) for row in rows]
    if actual_indices != expected_indices:
        raise ValueError("metadata.csv row_index is not contiguous and ordered")
    return rows


def validate_artifacts(input_dir: Path) -> tuple[Path, Path, list[dict[str, str]], Any]:
    import numpy as np

    input_dir = input_dir.expanduser().resolve()
    metadata_path = input_dir / "metadata.csv"
    embeddings_path = input_dir / "embeddings.npy"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Missing metadata: {metadata_path}")
    if not embeddings_path.is_file():
        raise FileNotFoundError(f"Missing embeddings: {embeddings_path}")

    rows = read_metadata(metadata_path)
    embeddings = np.load(embeddings_path, mmap_mode="r")
    if embeddings.ndim != 2:
        raise ValueError(f"Expected a 2D embedding matrix, got shape {embeddings.shape}")
    if len(rows) != embeddings.shape[0]:
        raise ValueError(
            f"Metadata/embedding mismatch: {len(rows)} rows versus {embeddings.shape[0]} vectors"
        )
    if not np.isfinite(embeddings).all():
        raise ValueError("Embedding matrix contains non-finite values")
    return metadata_path, embeddings_path, rows, embeddings


def create_fiftyone_dataset(
    dataset_name: str,
    rows: list[dict[str, str]],
    embeddings: Any,
    batch_size: int,
) -> Any:
    import fiftyone as fo

    dataset = fo.Dataset(dataset_name)
    dataset.persistent = True

    for start in range(0, len(rows), batch_size):
        end = min(start + batch_size, len(rows))
        samples = []
        for offset, row in enumerate(rows[start:end], start=start):
            samples.append(
                fo.Sample(
                    filepath=row["filepath"],
                    tags=[row["split"]],
                    embedding_row=int(row["row_index"]),
                    relative_filepath=row["relative_filepath"],
                    genus_label=row["genus_label"],
                    taxonomic_path=row["taxonomic_path"],
                    phylum=row["phylum"],
                    taxonomic_class=row["taxonomic_class"],
                    order=row["order"],
                    family=row["family"],
                    genus=row["genus"],
                    ground_truth=fo.Classification(label=row["genus_label"]),
                    dinov3_embedding=embeddings[offset].astype("float32").tolist(),
                )
            )
        dataset.add_samples(samples, progress=False)
        print(f"FiftyOne import: {end:,}/{len(rows):,}")

    dataset.info = {
        "embedding_field": EMBEDDING_FIELD,
        "embedding_dimension": int(embeddings.shape[1]),
        "number_of_samples": len(rows),
        "taxonomy_fields": [
            "phylum",
            "taxonomic_class",
            "order",
            "family",
            "genus",
        ],
    }
    dataset.save()
    return dataset


def main() -> None:
    args = parse_args()
    if args.import_batch_size <= 0:
        raise ValueError("--import-batch-size must be strictly positive")

    import fiftyone as fo
    import fiftyone.brain as fob

    _, _, rows, embeddings = validate_artifacts(args.input_dir)
    brain_key = args.brain_key or f"dinov3_{args.method}_2d"

    if fo.dataset_exists(args.dataset_name):
        if args.rebuild:
            fo.delete_dataset(args.dataset_name)
            dataset = create_fiftyone_dataset(
                args.dataset_name, rows, embeddings, args.import_batch_size
            )
        else:
            dataset = fo.load_dataset(args.dataset_name)
            if len(dataset) != len(rows):
                raise ValueError(
                    f"Existing FiftyOne dataset has {len(dataset)} samples, expected {len(rows)}. "
                    "Use --rebuild to recreate it."
                )
            print(f"Reusing persistent FiftyOne dataset: {args.dataset_name}")
    else:
        dataset = create_fiftyone_dataset(
            args.dataset_name, rows, embeddings, args.import_batch_size
        )

    if brain_key not in dataset.list_brain_runs():
        print(f"Computing {args.method.upper()} projection: {brain_key}")
        fob.compute_visualization(
            dataset,
            embeddings=EMBEDDING_FIELD,
            method=args.method,
            num_dims=2,
            brain_key=brain_key,
            seed=args.seed,
            create_index=True,
            verbose=True,
        )
        dataset.save()
    else:
        print(f"Reusing existing FiftyOne Brain run: {brain_key}")

    print(f"Dataset  : {args.dataset_name}")
    print(f"Brain run: {brain_key}")
    print("Color the Embeddings panel by order, family, or genus.")

    if not args.no_launch:
        session = fo.launch_app(dataset)
        session.wait()


if __name__ == "__main__":
    main()
