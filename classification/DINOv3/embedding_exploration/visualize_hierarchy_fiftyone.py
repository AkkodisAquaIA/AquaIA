"""Create focused FiftyOne views and local UMAPs along the taxonomy.

The script reuses the embeddings already stored in the persistent FiftyOne
dataset. It does not run DINOv3 again.
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Mapping
from typing import Any


DEFAULT_DATASET_NAME = "aquaia-mars2026-train-dinov3"
EMBEDDING_FIELD = "dinov3_embedding"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build coarse-to-fine saved views and local UMAP projections."
    )
    parser.add_argument("--dataset-name", default=DEFAULT_DATASET_NAME)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--families-per-order",
        type=int,
        default=2,
        help="Number of well-represented multi-genus families to inspect per order.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute existing saved views and Brain runs with the same names.",
    )
    parser.add_argument(
        "--no-launch",
        action="store_true",
        help="Compute and save the hierarchy views without opening the FiftyOne App.",
    )
    return parser.parse_args()


def slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def sorted_counts(counts: Mapping[str, int]) -> list[tuple[str, int]]:
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))


def save_view(dataset: Any, name: str, view: Any, description: str) -> None:
    dataset.save_view(name, view, description=description, overwrite=True)
    print(f"Saved view: {name} ({len(view):,} images)")


def compute_local_umap(
    dataset: Any,
    view: Any,
    brain_key: str,
    seed: int,
    overwrite: bool,
) -> None:
    import fiftyone.brain as fob

    existing_runs = dataset.list_brain_runs()
    if brain_key in existing_runs:
        if not overwrite:
            print(f"Reusing Brain run: {brain_key}")
            return
        dataset.delete_brain_run(brain_key)

    print(f"Computing local UMAP: {brain_key} ({len(view):,} images)")
    fob.compute_visualization(
        view,
        embeddings=EMBEDDING_FIELD,
        method="umap",
        num_dims=2,
        brain_key=brain_key,
        seed=seed,
        create_index=True,
        verbose=True,
    )


def main() -> None:
    args = parse_args()
    if args.families_per_order <= 0:
        raise ValueError("--families-per-order must be strictly positive")

    import fiftyone as fo
    from fiftyone import ViewField as F

    if not fo.dataset_exists(args.dataset_name):
        raise ValueError(
            f"FiftyOne dataset {args.dataset_name!r} does not exist. Run "
            "visualize_fiftyone.py first."
        )

    dataset = fo.load_dataset(args.dataset_name)
    embedded = dataset.exists(EMBEDDING_FIELD)
    if len(embedded) != len(dataset):
        raise ValueError(
            f"Only {len(embedded):,}/{len(dataset):,} samples contain {EMBEDDING_FIELD}"
        )

    order_counts = sorted_counts(embedded.count_values("order"))
    top_orders = [name for name, _ in order_counts[:2]]
    if len(top_orders) < 2:
        raise ValueError("At least two distinct orders are required")

    print("Selected orders:")
    for order in top_orders:
        print(f"- {order}: {dict(order_counts)[order]:,} images")

    top_orders_view = embedded.match(F("order").is_in(top_orders))
    top_orders_view_name = "hierarchy_01_top2_orders"
    top_orders_brain_key = "hierarchy_01_top2_orders_umap"
    save_view(
        dataset,
        top_orders_view_name,
        top_orders_view,
        "Two most represented orders; color by order.",
    )
    compute_local_umap(
        dataset,
        top_orders_view,
        top_orders_brain_key,
        args.seed,
        args.overwrite,
    )

    selected_family_views: list[tuple[str, str, Any, int, int]] = []
    for order in top_orders:
        order_view = embedded.match(F("order") == order)
        order_slug = slug(order)
        order_view_name = f"hierarchy_02_{order_slug}_families"
        order_brain_key = f"hierarchy_02_{order_slug}_families_umap"
        save_view(
            dataset,
            order_view_name,
            order_view,
            f"All families within {order}; color by family.",
        )
        compute_local_umap(
            dataset,
            order_view,
            order_brain_key,
            args.seed,
            args.overwrite,
        )

        family_counts = sorted_counts(order_view.count_values("family"))
        eligible_families: list[tuple[str, int, int]] = []
        for family, image_count in family_counts:
            family_view = order_view.match(F("family") == family)
            genus_count = len(family_view.distinct("genus"))
            if genus_count >= 2:
                eligible_families.append((family, image_count, genus_count))

        selected_families = eligible_families[: args.families_per_order]
        if len(selected_families) < args.families_per_order:
            raise ValueError(
                f"Only {len(selected_families)} multi-genus families found in {order}"
            )

        print(f"Selected multi-genus families for {order}:")
        for family, image_count, genus_count in selected_families:
            print(f"- {family}: {image_count:,} images, {genus_count} genera")
            family_view = order_view.match(F("family") == family)
            selected_family_views.append(
                (order, family, family_view, image_count, genus_count)
            )

    selected_family_names = [family for _, family, _, _, _ in selected_family_views]
    combined_family_view = top_orders_view.match(
        F("family").is_in(selected_family_names)
    )
    combined_view_name = "hierarchy_03_selected_families_genera"
    combined_brain_key = "hierarchy_03_selected_families_genera_umap"
    save_view(
        dataset,
        combined_view_name,
        combined_family_view,
        "Selected multi-genus families from the two main orders; color by genus.",
    )
    compute_local_umap(
        dataset,
        combined_family_view,
        combined_brain_key,
        args.seed,
        args.overwrite,
    )

    for order, family, family_view, _, genus_count in selected_family_views:
        family_slug = slug(family)
        view_name = f"hierarchy_04_{slug(order)}_{family_slug}_genera"
        brain_key = f"hierarchy_04_{slug(order)}_{family_slug}_genera_umap"
        save_view(
            dataset,
            view_name,
            family_view,
            f"The {genus_count} genera within {family} ({order}); color by genus.",
        )
        compute_local_umap(
            dataset,
            family_view,
            brain_key,
            args.seed,
            args.overwrite,
        )

    dataset.save()
    print("\nHierarchy exploration is ready.")
    print("Open a hierarchy_* saved view, then select its matching *_umap Brain run.")
    print("Suggested color fields: order -> family -> genus.")

    if not args.no_launch:
        initial_view = dataset.load_saved_view(top_orders_view_name)
        session = fo.launch_app(initial_view)
        session.wait()


if __name__ == "__main__":
    main()
