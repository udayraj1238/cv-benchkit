"""Tests for conversion between LabelMe JSON and COCO."""

import json
from pathlib import Path
from typing import Any

import pytest

from cv_benchkit import COCODataset, coco_to_labelme, labelme_to_coco
from cv_benchkit.converters import COCOAnnotation, COCOCategory, COCOImage


@pytest.fixture
def export_dataset() -> COCODataset:
    return COCODataset(
        images=[
            COCOImage(id=17, file_name="a/view.jpg", width=640, height=480),
            COCOImage(id=3, file_name="empty.png", width=320, height=240),
        ],
        categories=[COCOCategory(id=9, name="café"), COCOCategory(id=4, name="bird")],
        annotations=[
            COCOAnnotation(id=1, image_id=17, category_id=9, bbox=[1.5, 2, 3, 4], area=12),
            COCOAnnotation(id=2, image_id=17, category_id=4, bbox=[5, 7, 2, 3], area=6),
        ],
    )


def test_export_schema_and_round_trip(export_dataset: COCODataset, tmp_path: Path) -> None:
    directory = tmp_path / "nested" / "labels"
    paths = coco_to_labelme(export_dataset, str(directory))
    assert paths == [directory / "view.json", directory / "empty.json"]
    document, empty = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    assert empty == {
        "version": "5.0.1",
        "flags": {},
        "shapes": [],
        "imagePath": "empty.png",
        "imageData": None,
        "imageHeight": 240,
        "imageWidth": 320,
    }
    assert document["imagePath"] == "a/view.jpg"
    assert document["shapes"][0] == {
        "label": "café",
        "points": [[1.5, 2], [4.5, 6]],
        "group_id": None,
        "shape_type": "rectangle",
        "flags": {},
    }
    restored = labelme_to_coco(directory)
    names = {cat.id: cat.name for cat in restored.categories}
    images = {img.id: img.file_name for img in restored.images}
    assert [(images[a.image_id], names[a.category_id], a.bbox) for a in restored.annotations] == [
        ("a/view.jpg", "café", [1.5, 2, 3, 4]),
        ("a/view.jpg", "bird", [5, 7, 2, 3]),
    ]
    assert sorted(images.values()) == ["a/view.jpg", "empty.png"]


def test_export_version_and_file_guard(export_dataset: COCODataset, tmp_path: Path) -> None:
    path = coco_to_labelme(export_dataset, tmp_path, version="5.4.0")[0]
    assert json.loads(path.read_text(encoding="utf-8"))["version"] == "5.4.0"
    with pytest.raises(NotADirectoryError):
        coco_to_labelme(export_dataset, path)


def test_export_rejects_unknown_category(export_dataset: COCODataset, tmp_path: Path) -> None:
    export_dataset.annotations[-1].category_id = 99
    with pytest.raises(ValueError, match="category_id 99"):
        coco_to_labelme(export_dataset, tmp_path)
    assert not list(tmp_path.iterdir())


def test_export_rejects_duplicate_stems(export_dataset: COCODataset, tmp_path: Path) -> None:
    export_dataset.images[-1].file_name = "b/view.png"
    with pytest.raises(ValueError, match="collide"):
        coco_to_labelme(export_dataset, tmp_path)
    assert not list(tmp_path.iterdir())


def _write_labelme(
    path: Path,
    *,
    image_path: str = "image.jpg",
    width: int | None = 640,
    height: int | None = 480,
    shapes: list[dict[str, Any]] | None = None,
) -> Path:
    document = {
        "imageHeight": height,
        "imagePath": image_path,
        "imageWidth": width,
        "shapes": [] if shapes is None else shapes,
    }
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def test_labelme_to_coco_converts_rectangle(tmp_path: Path) -> None:
    json_path = _write_labelme(
        tmp_path / "rectangle.json",
        shapes=[
            {
                "label": "person",
                "points": [[200, 300], [100, 50]],
                "shape_type": "rectangle",
            }
        ],
    )

    result = labelme_to_coco(json_path)

    assert isinstance(result, COCODataset)
    assert result.images[0].file_name == "image.jpg"
    assert result.categories[0].model_dump() == {
        "id": 1,
        "name": "person",
        "supercategory": "",
    }
    assert result.annotations[0].model_dump() == {
        "id": 1,
        "image_id": 1,
        "category_id": 1,
        "bbox": [100.0, 50.0, 100.0, 250.0],
        "area": 25000.0,
        "iscrowd": 0,
    }


def test_labelme_to_coco_converts_polygon_to_tight_bbox(tmp_path: Path) -> None:
    json_path = _write_labelme(
        tmp_path / "polygon.json",
        shapes=[
            {
                "label": "sign",
                "points": [[10, 30], [25, 10], [40, 35], [20, 50]],
                "shape_type": "polygon",
            }
        ],
    )

    annotation = labelme_to_coco(json_path).annotations[0]

    assert annotation.bbox == [10.0, 10.0, 30.0, 40.0]
    assert annotation.area == 1200.0


def test_labelme_to_coco_converts_directory_in_sorted_order(tmp_path: Path) -> None:
    _write_labelme(
        tmp_path / "b.json",
        image_path="second.jpg",
        shapes=[{"label": "zebra", "points": [[0, 0], [20, 10]], "shape_type": "rectangle"}],
    )
    _write_labelme(
        tmp_path / "a.json",
        image_path="first.jpg",
        shapes=[{"label": "apple", "points": [[1, 2], [4, 8]], "shape_type": "rectangle"}],
    )

    result = labelme_to_coco(tmp_path)

    assert [image.file_name for image in result.images] == ["first.jpg", "second.jpg"]
    assert [category.name for category in result.categories] == ["apple", "zebra"]
    assert [annotation.category_id for annotation in result.annotations] == [1, 2]


def test_labelme_to_coco_empty_directory(tmp_path: Path) -> None:
    result = labelme_to_coco(tmp_path)

    assert result == COCODataset(images=[], annotations=[], categories=[])


def test_labelme_to_coco_rejects_missing_path(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        labelme_to_coco(tmp_path / "missing.json")


def test_labelme_to_coco_rejects_non_json_file(tmp_path: Path) -> None:
    text_path = tmp_path / "annotations.txt"
    text_path.write_text("not json", encoding="utf-8")

    with pytest.raises(ValueError, match="Expected a LabelMe JSON file"):
        labelme_to_coco(text_path)


def test_labelme_to_coco_uses_explicit_categories(tmp_path: Path) -> None:
    json_path = _write_labelme(
        tmp_path / "explicit.json",
        shapes=[{"label": "dog", "points": [[0, 0], [5, 5]], "shape_type": "rectangle"}],
    )

    result = labelme_to_coco(json_path, categories=["cat", "dog"])

    assert [category.name for category in result.categories] == ["cat", "dog"]
    assert result.annotations[0].category_id == 2


def test_labelme_to_coco_rejects_unknown_category(tmp_path: Path) -> None:
    json_path = _write_labelme(
        tmp_path / "unknown.json",
        shapes=[{"label": "dog", "points": [[0, 0], [5, 5]], "shape_type": "rectangle"}],
    )

    with pytest.raises(ValueError, match="Label 'dog' not in categories"):
        labelme_to_coco(json_path, categories=["cat"])


@pytest.mark.parametrize(("width", "height"), [(None, 480), (640, None), (0, 480), (640, -1)])
def test_labelme_to_coco_rejects_invalid_dimensions(
    tmp_path: Path,
    width: int | None,
    height: int | None,
) -> None:
    json_path = _write_labelme(
        tmp_path / "invalid-dimensions.json",
        width=width,
        height=height,
    )

    with pytest.raises(ValueError, match="must be positive integers"):
        labelme_to_coco(json_path)


def test_labelme_to_coco_rejects_missing_image_path(tmp_path: Path) -> None:
    json_path = _write_labelme(tmp_path / "missing-image.json", image_path="")

    with pytest.raises(ValueError, match="Missing or invalid imagePath"):
        labelme_to_coco(json_path)


@pytest.mark.parametrize(
    ("shape_type", "points", "message"),
    [
        ("rectangle", [[0, 0]], "exactly two points"),
        ("polygon", [[0, 0], [1, 1]], "at least three points"),
        ("circle", [[0, 0], [1, 1]], "Unsupported LabelMe shape type"),
    ],
)
def test_labelme_to_coco_rejects_invalid_shapes(
    tmp_path: Path,
    shape_type: str,
    points: list[list[int]],
    message: str,
) -> None:
    json_path = _write_labelme(
        tmp_path / "invalid-shape.json",
        shapes=[{"label": "object", "points": points, "shape_type": shape_type}],
    )

    with pytest.raises(ValueError, match=message):
        labelme_to_coco(json_path)
