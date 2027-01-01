"""CLI entry point for cv-benchkit.

Subcommands
-----------
- ``cv-benchkit convert`` — convert between dataset formats
- ``cv-benchkit validate`` — validate a COCO JSON file
- ``cv-benchkit stats`` — print summary statistics of a COCO JSON file
- ``cv-benchkit diff`` — compare two COCO datasets by image and category name
- ``cv-benchkit lint`` — audit a COCO JSON file for dataset quality issues
- ``cv-benchkit split`` — split a COCO dataset into train and validation JSON files
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from cv_benchkit import __version__
from cv_benchkit.converters import (
    COCODataset,
    coco_to_voc,
    coco_to_yolo,
    validate_coco_file,
    voc_to_coco,
    yolo_to_coco,
)


def _split_dataset(
    coco: COCODataset,
    train_ratio: float,
    seed: int,
) -> tuple[COCODataset, COCODataset]:
    """Split a COCO dataset into train and validation subsets.

    Parameters
    ----------
    coco : COCODataset
        The full COCO dataset.
    train_ratio : float
        Fraction of images to assign to the training set (0.0 < train_ratio < 1.0).
    seed : int
        Random seed for reproducible shuffling.

    Returns
    -------
    tuple[COCODataset, COCODataset]
        (train_dataset, val_dataset) with shared categories.
    """
    import random

    rng = random.Random(seed)

    # Collect unique image IDs deterministically from all images (including
    # unannotated ones) and shuffle them. Sorting before shuffling ensures
    # the seeded split does not depend on set iteration/hash order.
    all_image_ids = sorted({img.id for img in coco.images})
    rng.shuffle(all_image_ids)

    # Determine split point.
    n_total = len(all_image_ids)
    n_train = int(n_total * train_ratio)
    train_image_ids = set(all_image_ids[:n_train])
    val_image_ids = set(all_image_ids[n_train:])

    # Partition annotations by image membership.
    train_annotations = [ann for ann in coco.annotations if ann.image_id in train_image_ids]
    val_annotations = [ann for ann in coco.annotations if ann.image_id in val_image_ids]

    # Copy categories to both slices.
    train_categories = list(coco.categories)
    val_categories = list(coco.categories)

    # Build train and val datasets.
    train_images = [img for img in coco.images if img.id in train_image_ids]
    val_images = [img for img in coco.images if img.id in val_image_ids]

    train_coco = COCODataset(
        images=train_images,
        annotations=train_annotations,
        categories=train_categories,
    )
    val_coco = COCODataset(
        images=val_images,
        annotations=val_annotations,
        categories=val_categories,
    )

    return train_coco, val_coco


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cv-benchkit",
        description="Computer-vision benchmark toolkit: convert, validate and summarize datasets.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    diff_p = sub.add_parser("diff", help="Compare image names, categories and annotation counts.")
    diff_p.add_argument("file_a", type=Path, help="Baseline COCO JSON file.")
    diff_p.add_argument("file_b", type=Path, help="Comparison COCO JSON file.")
    diff_p.add_argument("--json", action="store_true", help="Print the report as JSON.")
    diff_p.add_argument("--strict", action="store_true", help="Exit with status 1 on differences.")

    # ── convert ──────────────────────────────────────────────────────────
    convert_p = sub.add_parser("convert", help="Convert between dataset formats.")
    convert_p.add_argument(
        "--from",
        dest="src_format",
        required=True,
        choices=["coco", "yolo", "voc"],
        help="Source format.",
    )
    convert_p.add_argument(
        "--to",
        dest="dst_format",
        required=True,
        choices=["coco", "yolo", "voc"],
        help="Target format.",
    )
    convert_p.add_argument(
        "--input",
        dest="input_path",
        required=True,
        help="Input file or directory.",
    )
    convert_p.add_argument(
        "--output",
        dest="output_path",
        required=True,
        help="Output directory.",
    )
    convert_p.add_argument(
        "--image-width",
        type=int,
        default=None,
        help="Image width (required for YOLO source).",
    )
    convert_p.add_argument(
        "--image-height",
        type=int,
        default=None,
        help="Image height (required for YOLO source).",
    )
    convert_p.add_argument(
        "--categories",
        nargs="+",
        default=None,
        help="Category names (required for YOLO/VOC source).",
    )

    # ── validate ─────────────────────────────────────────────────────────
    validate_p = sub.add_parser("validate", help="Validate a COCO JSON file.")
    validate_p.add_argument("file", help="Path to the COCO JSON file.")

    # ── stats ────────────────────────────────────────────────────────────
    stats_p = sub.add_parser("stats", help="Print summary statistics of a COCO JSON file.")
    stats_p.add_argument("file", help="Path to the COCO JSON file.")
    stats_p.add_argument(
        "--json",
        action="store_true",
        help="Print the statistics as JSON.",
    )

    # ── lint ─────────────────────────────────────────────────────────────
    lint_p = sub.add_parser("lint", help="Audit a COCO JSON file for dataset quality issues.")
    lint_p.add_argument("file", help="Path to the COCO JSON file.")
    lint_p.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 1 if any issues are found.",
    )
    lint_p.add_argument(
        "--json",
        action="store_true",
        help="Print the lint report as JSON.",
    )

    # ── filter ───────────────────────────────────────────────────────────
    filter_p = sub.add_parser(
        "filter",
        help="Filter a COCO dataset by category or bounding-box area.",
    )
    filter_p.add_argument("file", help="Path to the input COCO JSON file.")
    filter_p.add_argument(
        "-o", "--output", required=True, help="Path to the output COCO JSON file."
    )

    filter_p.add_argument(
        "--categories",
        help="Comma-separated category names or IDs.",
    )
    filter_p.add_argument(
        "--min-area",
        type=float,
        help="Drop annotations with area smaller than this value.",
    )
    filter_p.add_argument(
        "--max-area",
        type=float,
        help="Drop annotations with area larger than this value.",
    )
    filter_p.add_argument(
        "--drop-empty-images",
        action="store_true",
        help="Remove images that have no remaining annotations.",
    )

    # ── split ────────────────────────────────────────────────────────────
    split_p = sub.add_parser(
        "split",
        help="Split a COCO dataset into train and validation JSON files.",
    )
    split_p.add_argument(
        "input_json",
        help="Path to the input COCO JSON file.",
    )
    split_p.add_argument(
        "--train-ratio",
        type=float,
        default=0.8,
        help="Fraction of images for training (0.0 < train_ratio < 1.0). Default 0.8.",
    )
    split_p.add_argument(
        "--output-dir",
        type=str,
        default=".",
        help="Directory to write train.json and val.json. Default: current directory.",
    )
    split_p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible shuffling. Default: 42.",
    )
    return parser


def _cmd_convert(args: argparse.Namespace) -> int:
    src = args.src_format
    dst = args.dst_format
    inp = Path(args.input_path)
    out = Path(args.output_path)

    if src == dst:
        print(f"Error: source and target format are the same ({src}).", file=sys.stderr)
        return 1

    if not inp.exists():
        print(f"Error: input path '{inp}' not found.", file=sys.stderr)
        return 1

    if src == "coco" and inp.is_dir():
        print(
            f"Error: input path '{inp}' is a directory, expected a COCO JSON file.",
            file=sys.stderr,
        )
        return 1

    if src in ("yolo", "voc") and not inp.is_dir():
        print(
            f"Error: input path '{inp}' must be a directory for {src.upper()} source format.",
            file=sys.stderr,
        )
        return 1

    if src == "coco":
        coco = validate_coco_file(inp)
        paths = coco_to_yolo(coco, out) if dst == "yolo" else coco_to_voc(coco, out)
        print(f"Wrote {len(paths)} files to {out}")
        return 0

    if src == "yolo":
        cats = args.categories
        if not cats:
            print("Error: --categories required for YOLO source.", file=sys.stderr)
            return 1
        w = args.image_width
        h = args.image_height
        if w is None or h is None:
            print(
                "Error: --image-width and --image-height required for YOLO source.", file=sys.stderr
            )
            return 1
        if w <= 0 or h <= 0:
            print(
                "Error: --image-width and --image-height must be positive integers.",
                file=sys.stderr,
            )
            return 1
        stems = [p.stem for p in inp.glob("*.txt")]
        image_sizes = {s: (w, h) for s in stems}
        coco = yolo_to_coco(inp, image_sizes, cats)
        if dst == "coco":
            out.mkdir(parents=True, exist_ok=True)
            json_path = out / "annotations.json"
            json_path.write_text(
                json.dumps(coco.model_dump(), indent=2),
                encoding="utf-8",
            )
            print(f"Wrote {json_path}")
        else:  # voc
            paths = coco_to_voc(coco, out)
            print(f"Wrote {len(paths)} files to {out}")
        return 0

    if src == "voc":
        cats = args.categories
        if not cats:
            print("Error: --categories required for VOC source.", file=sys.stderr)
            return 1
        coco = voc_to_coco(inp, cats)
        if dst == "coco":
            out.mkdir(parents=True, exist_ok=True)
            json_path = out / "annotations.json"
            json_path.write_text(
                json.dumps(coco.model_dump(), indent=2),
                encoding="utf-8",
            )
            print(f"Wrote {json_path}")
        else:  # yolo
            paths = coco_to_yolo(coco, out)
            print(f"Wrote {len(paths)} files to {out}")
        return 0

    return 1  # pragma: no cover


def _cmd_validate(args: argparse.Namespace) -> int:
    path = Path(args.file)
    if not path.exists():
        print(f"Error: file {path} not found.", file=sys.stderr)
        return 1
    if path.is_dir():
        print(f"Error: {path} is a directory, expected a JSON file.", file=sys.stderr)
        return 1
    try:
        coco = validate_coco_file(path)
    except Exception as exc:  # noqa: BLE001
        print(f"Validation FAILED: {exc}", file=sys.stderr)
        return 1
    msg = (
        f"Valid COCO dataset: {len(coco.images)} images, "
        f"{len(coco.annotations)} annotations, {len(coco.categories)} categories."
    )
    print(msg)
    return 0


# COCO area thresholds: small < 32**2 <= medium < 96**2 <= large.
_SMALL_AREA = 32.0**2
_LARGE_AREA = 96.0**2


def _percent(count: int, total: int) -> float:
    return 100.0 * count / total if total else 0.0


def _compute_stats(coco: COCODataset) -> dict[str, Any]:
    """Compute the summary statistics printed by ``cv-benchkit stats``.

    Box scales use the annotation ``area`` with the COCO thresholds. Aspect
    ratios are ``w / h`` of the bbox and skip boxes with zero height.
    """
    n_images = len(coco.images)
    n_annotations = len(coco.annotations)

    per_image = Counter(ann.image_id for ann in coco.annotations)
    counts_per_image = [per_image.get(img.id, 0) for img in coco.images]

    small = sum(1 for ann in coco.annotations if ann.area < _SMALL_AREA)
    large = sum(1 for ann in coco.annotations if ann.area >= _LARGE_AREA)
    medium = n_annotations - small - large

    per_category = Counter(ann.category_id for ann in coco.annotations)
    names = {cat.id: cat.name for cat in coco.categories}
    category_ids = list(names) + [cid for cid in per_category if cid not in names]
    categories: list[dict[str, Any]] = [
        {
            "id": cid,
            "name": names.get(cid, f"<unknown id {cid}>"),
            "count": per_category.get(cid, 0),
            "percent": _percent(per_category.get(cid, 0), n_annotations),
        }
        for cid in category_ids
    ]
    categories.sort(key=lambda c: (-c["count"], c["name"]))

    ratios = [ann.bbox[2] / ann.bbox[3] for ann in coco.annotations if ann.bbox[3] > 0]

    return {
        "overview": {
            "images": n_images,
            "annotations": n_annotations,
            "categories": len(coco.categories),
            "mean_annotations_per_image": (
                statistics.fmean(counts_per_image) if counts_per_image else 0.0
            ),
            "median_annotations_per_image": (
                float(statistics.median(counts_per_image)) if counts_per_image else 0.0
            ),
            "unannotated_images": sum(1 for c in counts_per_image if c == 0),
        },
        "box_scales": {
            name: {"count": count, "percent": _percent(count, n_annotations)}
            for name, count in (("small", small), ("medium", medium), ("large", large))
        },
        "categories": categories,
        "aspect_ratio": {
            "min": min(ratios) if ratios else None,
            "median": float(statistics.median(ratios)) if ratios else None,
            "max": max(ratios) if ratios else None,
            "mean": statistics.fmean(ratios) if ratios else None,
        },
    }


def _format_stats(stats: dict[str, Any]) -> str:
    def num(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.2f}"

    overview = stats["overview"]
    lines = [
        "Dataset overview",
        f"  Images:                    {overview['images']}",
        f"  Annotations:               {overview['annotations']}",
        f"  Categories:                {overview['categories']}",
        (
            f"  Annotations per image:     mean {num(overview['mean_annotations_per_image'])}, "
            f"median {num(overview['median_annotations_per_image'])}"
        ),
        f"  Unannotated images:        {overview['unannotated_images']}",
        "",
        "Box scales (COCO area)",
    ]
    labels = {
        "small": "Small  (< 32^2)",
        "medium": "Medium (32^2 to 96^2)",
        "large": "Large  (>= 96^2)",
    }
    for name, label in labels.items():
        scale = stats["box_scales"][name]
        lines.append(f"  {label:<24} {scale['count']:>8}  {scale['percent']:6.2f}%")
    lines += ["", "Category distribution"]
    if stats["categories"]:
        width = max(len(c["name"]) for c in stats["categories"])
        for cat in stats["categories"]:
            lines.append(f"  {cat['name']:<{width}}  {cat['count']:>8}  {cat['percent']:6.2f}%")
    else:
        lines.append("  (no categories)")
    ratio = stats["aspect_ratio"]
    lines += [
        "",
        "Aspect ratio (w / h)",
        (
            f"  min {num(ratio['min'])}, median {num(ratio['median'])}, "
            f"max {num(ratio['max'])}, mean {num(ratio['mean'])}"
        ),
    ]
    return "\n".join(lines)


def _cmd_stats(args: argparse.Namespace) -> int:
    path = Path(args.file)
    if not path.exists():
        print(f"Error: file {path} not found.", file=sys.stderr)
        return 1
    if path.is_dir():
        print(f"Error: {path} is a directory, expected a JSON file.", file=sys.stderr)
        return 1
    try:
        coco = validate_coco_file(path)
    except Exception as exc:  # noqa: BLE001
        print(f"Validation FAILED: {exc}", file=sys.stderr)
        return 1
    stats = _compute_stats(coco)
    if args.json:
        print(json.dumps(stats, indent=2))
    else:
        print(_format_stats(stats))
    return 0


_LINT_RULES = (
    "out_of_bounds",
    "duplicate_annotations",
    "unused_categories",
    "unannotated_images",
    "degenerate_boxes",
)


def _lint_coco(coco: COCODataset) -> dict[str, Any]:
    images = {img.id: img for img in coco.images}

    out_of_bounds: list[dict[str, Any]] = []
    degenerate_boxes: list[dict[str, Any]] = []
    duplicate_groups: dict[tuple[int, int, tuple[float, ...]], list[int]] = {}

    for ann in coco.annotations:
        x, y, w, h = ann.bbox
        image = images.get(ann.image_id)
        if image is not None and (x < 0 or y < 0 or x + w > image.width or y + h > image.height):
            out_of_bounds.append(
                {
                    "annotation_id": ann.id,
                    "image_id": ann.image_id,
                    "bbox": list(ann.bbox),
                    "image_size": [image.width, image.height],
                }
            )
        if w <= 0 or h <= 0:
            degenerate_boxes.append(
                {"annotation_id": ann.id, "image_id": ann.image_id, "bbox": list(ann.bbox)}
            )
        key = (ann.image_id, ann.category_id, tuple(ann.bbox))
        duplicate_groups.setdefault(key, []).append(ann.id)

    duplicates: list[dict[str, Any]] = [
        {
            "image_id": image_id,
            "category_id": category_id,
            "bbox": list(bbox),
            "annotation_ids": sorted(ids),
        }
        for (image_id, category_id, bbox), ids in duplicate_groups.items()
        if len(ids) > 1
    ]
    duplicates.sort(key=lambda d: d["annotation_ids"][0])

    used_categories = {ann.category_id for ann in coco.annotations}
    annotated_images = {ann.image_id for ann in coco.annotations}
    unused_categories = [
        {"id": cat.id, "name": cat.name}
        for cat in sorted(coco.categories, key=lambda c: c.id)
        if cat.id not in used_categories
    ]
    unannotated_images = [
        {"id": img.id, "file_name": img.file_name}
        for img in sorted(coco.images, key=lambda i: i.id)
        if img.id not in annotated_images
    ]

    issues: dict[str, list[dict[str, Any]]] = {
        "out_of_bounds": sorted(out_of_bounds, key=lambda d: d["annotation_id"]),
        "duplicate_annotations": duplicates,
        "unused_categories": unused_categories,
        "unannotated_images": unannotated_images,
        "degenerate_boxes": sorted(degenerate_boxes, key=lambda d: d["annotation_id"]),
    }
    summary: dict[str, int] = {rule: len(issues[rule]) for rule in _LINT_RULES}
    summary = {"total_issues": sum(summary.values()), **summary}
    return {"summary": summary, "issues": issues}


def _format_lint(report: dict[str, Any]) -> str:
    def describe(rule: str, issue: dict[str, Any]) -> str:
        if rule == "out_of_bounds":
            width, height = issue["image_size"]
            return (
                f"annotation {issue['annotation_id']} (image {issue['image_id']}): "
                f"bbox {issue['bbox']} exceeds {width}x{height} image"
            )
        if rule == "duplicate_annotations":
            return (
                f"annotations {issue['annotation_ids']} (image {issue['image_id']}, "
                f"category {issue['category_id']}): identical bbox {issue['bbox']}"
            )
        if rule == "unused_categories":
            return f"category {issue['id']} ({issue['name']}) has no annotations"
        if rule == "unannotated_images":
            return f"image {issue['id']} ({issue['file_name']}) has no annotations"
        return (
            f"annotation {issue['annotation_id']} (image {issue['image_id']}): "
            f"bbox {issue['bbox']} has zero or negative width/height"
        )

    titles = {
        "out_of_bounds": "Out-of-bounds boxes",
        "duplicate_annotations": "Duplicate annotations",
        "unused_categories": "Unused categories",
        "unannotated_images": "Unannotated images",
        "degenerate_boxes": "Zero-area or inverted boxes",
    }
    total = report["summary"]["total_issues"]
    if total == 0:
        return "No issues found."
    lines: list[str] = []
    for rule in _LINT_RULES:
        found = report["issues"][rule]
        if not found:
            continue
        lines.append(f"{titles[rule]} ({len(found)})")
        lines.extend(f"  {describe(rule, issue)}" for issue in found)
        lines.append("")
    lines.append(f"Found {total} issue(s).")
    return "\n".join(lines)


def _category_counts(coco: COCODataset) -> Counter[str]:
    """Count annotations by category name, including unused categories."""
    names = {category.id: category.name for category in coco.categories}
    counts = Counter(dict.fromkeys(names.values(), 0))
    for ann in coco.annotations:
        if ann.category_id not in names:
            raise ValueError(f"Unknown category ID {ann.category_id} in annotation {ann.id}")
        counts[names[ann.category_id]] += 1
    return counts


def _diff_datasets(a: COCODataset, b: COCODataset) -> dict[str, Any]:
    """Compare image names, category names and annotation counts from A to B.

    IDs are local to each dataset. Array ordering and box coordinates do not
    affect this summary. Positive deltas mean more annotations in B.
    """
    images_a = {image.file_name for image in a.images}
    images_b = {image.file_name for image in b.images}
    counts_a, counts_b = _category_counts(a), _category_counts(b)
    added = sorted(counts_b.keys() - counts_a.keys())
    removed = sorted(counts_a.keys() - counts_b.keys())
    deltas = {
        name: {"a": counts_a[name], "b": counts_b[name], "delta": counts_b[name] - counts_a[name]}
        for name in sorted(counts_a.keys() | counts_b.keys())
    }
    return {
        "has_diff": images_a != images_b or bool(added or removed) or counts_a != counts_b,
        "images": {
            "total_a": len(a.images),
            "total_b": len(b.images),
            "added": sorted(images_b - images_a),
            "removed": sorted(images_a - images_b),
        },
        "categories": {"added": added, "removed": removed, "annotation_deltas": deltas},
    }


def _cmd_diff(args: argparse.Namespace) -> int:
    try:
        report = _diff_datasets(validate_coco_file(args.file_a), validate_coco_file(args.file_b))
    except (OSError, TypeError, ValueError) as exc:
        print(f"Error comparing COCO files: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(report, indent=2))
    elif not report["has_diff"]:
        print("No differences in image names, categories or annotation counts.")
    else:
        images = report["images"]
        categories = report["categories"]
        print(f"Images: {images['total_a']} -> {images['total_b']}")
        for label, changes in (("Images", images), ("Categories", categories)):
            for change in ("added", "removed"):
                if changes[change]:
                    print(f"{label} {change}: {', '.join(changes[change])}")
        for name, counts in categories["annotation_deltas"].items():
            if counts["delta"]:
                print(f"{name} annotations: {counts['a']} -> {counts['b']} ({counts['delta']:+d})")
    return 1 if args.strict and report["has_diff"] else 0


def _cmd_lint(args: argparse.Namespace) -> int:
    path = Path(args.file)
    if not path.exists():
        print(f"Error: file {path} not found.", file=sys.stderr)
        return 1
    if path.is_dir():
        print(f"Error: {path} is a directory, expected a JSON file.", file=sys.stderr)
        return 1
    try:
        coco = validate_coco_file(path)
    except Exception as exc:  # noqa: BLE001
        print(f"Validation FAILED: {exc}", file=sys.stderr)
        return 1
    report = _lint_coco(coco)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(_format_lint(report))
    return 1 if args.strict and report["summary"]["total_issues"] else 0


def _cmd_filter(args: argparse.Namespace) -> int:
    input_path = Path(args.file)
    output_path = Path(args.output)

    if not input_path.exists():
        print(f"Error: input file '{input_path}' not found.", file=sys.stderr)
        return 1

    if input_path.is_dir():
        print(f"Error: input path '{input_path}' is a directory.", file=sys.stderr)
        return 1

    if args.min_area is not None and args.max_area is not None and args.min_area > args.max_area:
        print("Error: --min-area cannot exceed --max-area.", file=sys.stderr)
        return 1

    try:
        validate_coco_file(input_path)
        data = json.loads(input_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        print(f"Error: invalid COCO input: {exc}", file=sys.stderr)
        return 1

    original_annotations = data["annotations"]
    original_image_count = len(data["images"])

    selected_category_ids = None

    if args.categories is not None:
        requested_categories = [
            category.strip() for category in args.categories.split(",") if category.strip()
        ]

        if not requested_categories:
            print("Error: no valid categories provided.", file=sys.stderr)
            return 1

        known_ids = {category["id"] for category in data["categories"]}
        known_names = {category["name"]: category["id"] for category in data["categories"]}

        selected_category_ids = set()

        for category in requested_categories:
            if category in known_names:
                category_id = known_names[category]
            else:
                try:
                    category_id = int(category)
                except ValueError:
                    print(f"Error: category '{category}' not found.", file=sys.stderr)
                    return 1

            if category_id not in known_ids:
                print(f"Error: category '{category}' not found.", file=sys.stderr)
                return 1

            selected_category_ids.add(category_id)

    filtered_annotations = []

    for annotation in original_annotations:
        if (
            selected_category_ids is not None
            and annotation["category_id"] not in selected_category_ids
        ):
            continue

        if args.min_area is not None and annotation["area"] < args.min_area:
            continue

        if args.max_area is not None and annotation["area"] > args.max_area:
            continue

        filtered_annotations.append(annotation)

    data["annotations"] = filtered_annotations

    removed_images = 0

    if args.drop_empty_images:
        used_image_ids = {annotation["image_id"] for annotation in filtered_annotations}
        data["images"] = [image for image in data["images"] if image["id"] in used_image_ids]
        removed_images = original_image_count - len(data["images"])

    try:
        output_path.write_text(
            json.dumps(data, indent=2) + "\n",
            encoding="utf-8",
        )
    except OSError as exc:
        print(f"Error: could not write output file: {exc}", file=sys.stderr)
        return 1

    kept = len(filtered_annotations)
    dropped = len(original_annotations) - kept

    print(f"Filtering complete: {output_path}")
    print(f"Annotations kept: {kept}")
    print(f"Annotations dropped: {dropped}")
    print(f"Images remaining: {len(data['images'])}")
    print(f"Empty images removed: {removed_images}")

    return 0


def _cmd_split(args: argparse.Namespace) -> int:
    """Handle the ``cv-benchkit split`` command."""
    # Validate train_ratio bounds.
    train_ratio = args.train_ratio
    if not 0.0 < train_ratio < 1.0:
        print(
            f"Error: --train-ratio must be in (0.0, 1.0), got {train_ratio}.",
            file=sys.stderr,
        )
        return 1

    input_path = Path(args.input_json)
    output_dir = Path(args.output_dir)
    seed = args.seed

    if not input_path.exists():
        print(f"Error: input file '{input_path}' not found.", file=sys.stderr)
        return 1

    if input_path.is_dir():
        print(
            f"Error: input path '{input_path}' is a directory, expected a JSON file.",
            file=sys.stderr,
        )
        return 1

    try:
        coco = validate_coco_file(input_path)
    except Exception as exc:  # noqa: BLE001
        print(f"Error: invalid COCO input: {exc}", file=sys.stderr)
        return 1

    # Ensure output directory exists.
    output_dir.mkdir(parents=True, exist_ok=True)

    # Split the dataset.
    train_coco, val_coco = _split_dataset(coco, train_ratio, seed)

    # Write output files.
    train_path = output_dir / "train.json"
    val_path = output_dir / "val.json"

    train_path.write_text(json.dumps(train_coco.model_dump(), indent=2) + "\n", encoding="utf-8")
    val_path.write_text(json.dumps(val_coco.model_dump(), indent=2) + "\n", encoding="utf-8")

    print(f"Split complete: {input_path} -> {output_dir}/")
    print(f"  Train: {len(train_coco.images)} images, {len(train_coco.annotations)} annotations")
    print(f"  Val:   {len(val_coco.images)} images, {len(val_coco.annotations)} annotations")

    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "convert":
        return _cmd_convert(args)
    if args.command == "validate":
        return _cmd_validate(args)
    if args.command == "diff":
        return _cmd_diff(args)
    if args.command == "stats":
        return _cmd_stats(args)
    if args.command == "lint":
        return _cmd_lint(args)
    if args.command == "filter":
        return _cmd_filter(args)
    if args.command == "split":
        return _cmd_split(args)

    parser.print_help()
    return 1  # pragma: no cover
