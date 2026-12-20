"""Tests for comparing COCO datasets from the command line."""

import json
from pathlib import Path

import pytest

from cv_benchkit.cli import _diff_datasets, main
from cv_benchkit.converters import COCOAnnotation, COCOCategory, COCODataset, COCOImage


def _dataset(extra: str = "empty", count: int = 2, category_id: int = 7) -> COCODataset:
    return COCODataset(
        images=[
            COCOImage(id=1, file_name="a.jpg", width=16, height=16),
            COCOImage(id=2, file_name=f"{extra}.jpg", width=16, height=16),
        ],
        categories=[COCOCategory(id=category_id, name="cat"), COCOCategory(id=8, name=extra)],
        annotations=[
            COCOAnnotation(id=i, image_id=1, category_id=category_id, bbox=[0, 0, 2, 2], area=4)
            for i in range(count)
        ],
    )


def _save(path: Path, data: COCODataset) -> str:
    path.write_text(data.model_dump_json(), encoding="utf-8")
    return str(path)


def test_diff_ignores_order_and_local_ids(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a, b = _dataset(), _dataset(category_id=99)
    b.images.reverse()
    b.categories.reverse()
    b.annotations.reverse()
    assert not _diff_datasets(a, b)["has_diff"]
    args = ["diff", _save(tmp_path / "a.json", a), _save(tmp_path / "b.json", b), "--strict"]
    assert main(args) == 0
    assert "No differences" in capsys.readouterr().out


def test_diff_reports_unused_categories_and_images(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a, b = _dataset(), _dataset("new", 1, 99)
    args = ["diff", _save(tmp_path / "a.json", a), _save(tmp_path / "b.json", b)]
    assert main([*args, "--json", "--strict"]) == 1
    assert json.loads(capsys.readouterr().out) == {
        "has_diff": True,
        "images": {"total_a": 2, "total_b": 2, "added": ["new.jpg"], "removed": ["empty.jpg"]},
        "categories": {
            "added": ["new"],
            "removed": ["empty"],
            "annotation_deltas": {
                "cat": {"a": 2, "b": 1, "delta": -1},
                "empty": {"a": 0, "b": 0, "delta": 0},
                "new": {"a": 0, "b": 0, "delta": 0},
            },
        },
    }
    assert main(args) == 0
    out = capsys.readouterr().out
    assert "new.jpg" in out and "cat annotations: 2 -> 1 (-1)" in out


def test_each_difference_alone_sets_flag() -> None:
    a = _dataset()
    b = _dataset(count=3)
    report = _diff_datasets(a, b)
    assert report["has_diff"]
    assert report["categories"]["annotation_deltas"]["cat"]["delta"] == 1
    b = _dataset()
    b.categories.pop()
    assert _diff_datasets(a, b)["has_diff"]
    b = _dataset()
    b.images.pop()
    assert _diff_datasets(a, b)["has_diff"]


@pytest.mark.parametrize("bad", ["missing", "directory", "invalid", "schema", "array"])
@pytest.mark.parametrize("first", [True, False])
def test_invalid_inputs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], bad: str, first: bool
) -> None:
    valid = _save(tmp_path / "valid.json", _dataset())
    path = tmp_path / bad
    if bad == "directory":
        path.mkdir()
    elif bad != "missing":
        path.write_text({"invalid": "{", "schema": "{}", "array": "[]"}[bad], encoding="utf-8")
    files = [str(path), valid] if first else [valid, str(path)]
    assert main(["diff", *files, "--json"]) == 1
    captured = capsys.readouterr()
    assert not captured.out
    assert "Error" in captured.err
