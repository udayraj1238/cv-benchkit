"""Bounding-box format converters and dataset schema translators.

Supported bbox formats
----------------------
- **xyxy**: ``[x_min, y_min, x_max, y_max]`` (absolute pixels)
- **xywh**: ``[x_min, y_min, width, height]``  (COCO-style)
- **cxcywh**: ``[center_x, center_y, width, height]``
- **normalized / YOLO**: ``[cx, cy, w, h]`` in ``[0, 1]`` relative to image size

Supported dataset schemas
-------------------------
- COCO JSON
- YOLO txt (one ``.txt`` per image)
- Pascal VOC XML
- LabelMe JSON
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from xml.dom import minidom

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field, field_validator, model_validator

# ---------------------------------------------------------------------------
# Pydantic models for validation
# ---------------------------------------------------------------------------


class BBox(BaseModel):
    """A single bounding box with non-negative dimensions and format metadata."""

    coords: list[float]
    fmt: str  # "xyxy" | "xywh" | "cxcywh" | "normalized"

    @field_validator("coords")
    @classmethod
    def _four_elements(cls, v: list[float]) -> list[float]:
        if len(v) != 4:
            msg = f"coords must have exactly 4 elements, got {len(v)}"
            raise ValueError(msg)
        return v

    @field_validator("fmt")
    @classmethod
    def _valid_fmt(cls, v: str) -> str:
        allowed = {"xyxy", "xywh", "cxcywh", "normalized"}
        if v not in allowed:
            msg = f"fmt must be one of {allowed}, got {v!r}"
            raise ValueError(msg)
        return v

    @model_validator(mode="after")
    def _non_negative_dimensions(self) -> BBox:
        width, height = self.coords[2:]
        if self.fmt == "xyxy":
            width -= self.coords[0]
            height -= self.coords[1]
        if width < 0 or height < 0:
            msg = "Box width and height must be non-negative"
            raise ValueError(msg)
        return self


class COCOAnnotation(BaseModel):
    """Minimal COCO annotation record with a finite, non-negative area."""

    id: int
    image_id: int
    category_id: int
    bbox: list[float]  # xywh
    area: float = Field(ge=0, allow_inf_nan=False)
    iscrowd: int = Field(default=0, ge=0, le=1)

    @field_validator("bbox")
    @classmethod
    def _four(cls, v: list[float]) -> list[float]:
        if len(v) != 4:
            msg = f"bbox must have 4 elements, got {len(v)}"
            raise ValueError(msg)
        return v


class COCOImage(BaseModel):
    """Minimal COCO image record."""

    id: int
    file_name: str
    width: int
    height: int

    @field_validator("width", "height")
    @classmethod
    def _positive(cls, v: int) -> int:
        if v <= 0:
            msg = "image dimensions must be positive"
            raise ValueError(msg)
        return v

    @field_validator("file_name")
    @classmethod
    def _non_empty_file_name(cls, v: str) -> str:
        if not v.strip():
            msg = "file_name must be a non-empty string"
            raise ValueError(msg)
        return v


class COCOCategory(BaseModel):
    """Minimal COCO category record."""

    id: int
    name: str
    supercategory: str = ""


class COCODataset(BaseModel):
    """Top-level COCO dataset container."""

    images: list[COCOImage]
    annotations: list[COCOAnnotation]
    categories: list[COCOCategory]


# ---------------------------------------------------------------------------
# Bbox format conversions (vectorized NumPy)
# ---------------------------------------------------------------------------


def xyxy_to_xywh(
    boxes: NDArray[np.floating[Any]],
    sanitize: bool = False,
) -> NDArray[np.floating[Any]]:
    """Convert ``(N, 4)`` boxes from xyxy to xywh format.

    Parameters
    ----------
    boxes : ndarray, shape ``(N, 4)``
        Each row is ``[x_min, y_min, x_max, y_max]``.
    sanitize : bool, default False
        If ``True``, swap inverted coordinates where ``x_max < x_min`` or
        ``y_max < y_min``. If ``False``, raise ``ValueError`` for inverted boxes.

    Returns
    -------
    ndarray, shape ``(N, 4)``
        Each row is ``[x_min, y_min, width, height]``.

    Raises
    ------
    ValueError
        If ``sanitize=False`` and any box has ``x_max < x_min`` or ``y_max < y_min``.

    Notes
    -----
    Input is cast to ``float64``, so the output is always ``float64``. A 1D
    input of shape ``(4,)`` is treated as a single box and returned with shape
    ``(1, 4)``. An empty ``(0, 4)`` input returns an empty ``(0, 4)`` array.

    Examples
    --------
    >>> import numpy as np
    >>> boxes = np.array([[10, 20, 50, 80], [0, 0, 100, 100]])
    >>> xyxy_to_xywh(boxes)
    array([[ 10.,  20.,  40.,  60.],
           [  0.,   0., 100., 100.]])

    A single 1D box is returned as a ``(1, 4)`` array:

    >>> xyxy_to_xywh(np.array([10, 20, 50, 80])).shape
    (1, 4)

    An empty input returns an empty ``(0, 4)`` array:

    >>> xyxy_to_xywh(np.empty((0, 4))).shape
    (0, 4)

    Inverted boxes raise ``ValueError`` unless ``sanitize=True``, which swaps
    the coordinates first:

    >>> inverted = np.array([[50, 80, 10, 20]])
    >>> xyxy_to_xywh(inverted)
    Traceback (most recent call last):
        ...
    ValueError: Found inverted bounding box where x_max < x_min or y_max < y_min
    >>> xyxy_to_xywh(inverted, sanitize=True)
    array([[10., 20., 40., 60.]])
    """
    boxes = np.asarray(boxes, dtype=np.float64)
    if boxes.ndim == 1:
        boxes = boxes.reshape(1, 4)
    if boxes.shape[0] == 0:
        return np.empty((0, 4), dtype=np.float64)

    inverted = (boxes[:, 2] < boxes[:, 0]) | (boxes[:, 3] < boxes[:, 1])
    if np.any(inverted):
        if not sanitize:
            msg = "Found inverted bounding box where x_max < x_min or y_max < y_min"
            raise ValueError(msg)
        boxes = boxes.copy()
        x_min = np.minimum(boxes[:, 0], boxes[:, 2])
        x_max = np.maximum(boxes[:, 0], boxes[:, 2])
        y_min = np.minimum(boxes[:, 1], boxes[:, 3])
        y_max = np.maximum(boxes[:, 1], boxes[:, 3])
        boxes[:, 0] = x_min
        boxes[:, 1] = y_min
        boxes[:, 2] = x_max
        boxes[:, 3] = y_max

    out = np.empty_like(boxes)
    out[:, 0] = boxes[:, 0]
    out[:, 1] = boxes[:, 1]
    out[:, 2] = boxes[:, 2] - boxes[:, 0]
    out[:, 3] = boxes[:, 3] - boxes[:, 1]
    return out


def xywh_to_xyxy(boxes: NDArray[np.floating[Any]]) -> NDArray[np.floating[Any]]:
    """Convert ``(N, 4)`` boxes from xywh to xyxy format.

    Parameters
    ----------
    boxes : ndarray, shape ``(N, 4)``
        Each row is ``[x_min, y_min, width, height]``.

    Returns
    -------
    ndarray, shape ``(N, 4)``
        Each row is ``[x_min, y_min, x_max, y_max]``.

    Raises
    ------
    ValueError
        If any box has negative width or height.
    """
    boxes = np.asarray(boxes, dtype=np.float64)
    if boxes.ndim == 1:
        boxes = boxes.reshape(1, 4)
    if boxes.shape[0] == 0:
        return np.empty((0, 4), dtype=np.float64)
    if np.any(boxes[:, 2] < 0) or np.any(boxes[:, 3] < 0):
        msg = "Box width and height must be non-negative"
        raise ValueError(msg)
    out = np.empty_like(boxes)
    out[:, 0] = boxes[:, 0]
    out[:, 1] = boxes[:, 1]
    out[:, 2] = boxes[:, 0] + boxes[:, 2]
    out[:, 3] = boxes[:, 1] + boxes[:, 3]
    return out


def xyxy_to_cxcywh(
    boxes: NDArray[np.floating[Any]],
    sanitize: bool = False,
) -> NDArray[np.floating[Any]]:
    """Convert ``(N, 4)`` boxes from xyxy to center-x/center-y/w/h format.

    Parameters
    ----------
    boxes : ndarray, shape ``(N, 4)``
        Each row is ``[x_min, y_min, x_max, y_max]``.
    sanitize : bool, default False
        If ``True``, swap inverted coordinates where ``x_max < x_min`` or
        ``y_max < y_min``. If ``False``, raise ``ValueError`` for inverted boxes.

    Returns
    -------
    ndarray, shape ``(N, 4)``
        Each row is ``[center_x, center_y, width, height]``.

    Raises
    ------
    ValueError
        If ``sanitize=False`` and any box has ``x_max < x_min`` or ``y_max < y_min``.
    """
    boxes = np.asarray(boxes, dtype=np.float64)
    if boxes.ndim == 1:
        boxes = boxes.reshape(1, 4)
    if boxes.shape[0] == 0:
        return np.empty((0, 4), dtype=np.float64)

    inverted = (boxes[:, 2] < boxes[:, 0]) | (boxes[:, 3] < boxes[:, 1])
    if np.any(inverted):
        if not sanitize:
            msg = "Found inverted bounding box where x_max < x_min or y_max < y_min"
            raise ValueError(msg)
        boxes = boxes.copy()
        boxes[:, 0], boxes[:, 2] = (
            np.minimum(boxes[:, 0], boxes[:, 2]),
            np.maximum(boxes[:, 0], boxes[:, 2]),
        )
        boxes[:, 1], boxes[:, 3] = (
            np.minimum(boxes[:, 1], boxes[:, 3]),
            np.maximum(boxes[:, 1], boxes[:, 3]),
        )

    out = np.empty_like(boxes)
    out[:, 2] = boxes[:, 2] - boxes[:, 0]  # width
    out[:, 3] = boxes[:, 3] - boxes[:, 1]  # height
    out[:, 0] = boxes[:, 0] + out[:, 2] / 2  # cx
    out[:, 1] = boxes[:, 1] + out[:, 3] / 2  # cy
    return out


def cxcywh_to_xyxy(boxes: NDArray[np.floating[Any]]) -> NDArray[np.floating[Any]]:
    """Convert ``(N, 4)`` boxes from center-x/center-y/w/h to xyxy.

    Parameters
    ----------
    boxes : ndarray, shape ``(N, 4)``
        Each row is ``[center_x, center_y, width, height]``.

    Returns
    -------
    ndarray, shape ``(N, 4)``
        Each row is ``[x_min, y_min, x_max, y_max]``, where
        ``x_min = center_x - width / 2``, ``y_min = center_y - height / 2``,
        ``x_max = center_x + width / 2`` and ``y_max = center_y + height / 2``.

    Raises
    ------
    ValueError
        If any box has negative width or height.

    Notes
    -----
    Input is cast to ``float64``, so the output is always ``float64``. A 1D
    input of shape ``(4,)`` is treated as a single box and returned with shape
    ``(1, 4)``. An empty ``(0, 4)`` input returns an empty ``(0, 4)`` array.

    Examples
    --------
    >>> import numpy as np
    >>> boxes = np.array([[50, 60, 40, 80], [0, 0, 10, 20]])
    >>> cxcywh_to_xyxy(boxes)
    array([[ 30.,  20.,  70., 100.],
           [ -5., -10.,   5.,  10.]])

    A single 1D box is returned as a ``(1, 4)`` array:

    >>> cxcywh_to_xyxy(np.array([50, 60, 40, 80])).shape
    (1, 4)

    An empty input returns an empty ``(0, 4)`` array:

    >>> cxcywh_to_xyxy(np.empty((0, 4))).shape
    (0, 4)

    A negative width or height raises ``ValueError``:

    >>> cxcywh_to_xyxy(np.array([[50, 60, -1, 80]]))
    Traceback (most recent call last):
        ...
    ValueError: Box width and height must be non-negative
    """
    boxes = np.asarray(boxes, dtype=np.float64)
    if boxes.ndim == 1:
        boxes = boxes.reshape(1, 4)
    if boxes.shape[0] == 0:
        return np.empty((0, 4), dtype=np.float64)
    if np.any(boxes[:, 2] < 0) or np.any(boxes[:, 3] < 0):
        msg = "Box width and height must be non-negative"
        raise ValueError(msg)
    out = np.empty_like(boxes)
    half_w = boxes[:, 2] / 2
    half_h = boxes[:, 3] / 2
    out[:, 0] = boxes[:, 0] - half_w
    out[:, 1] = boxes[:, 1] - half_h
    out[:, 2] = boxes[:, 0] + half_w
    out[:, 3] = boxes[:, 1] + half_h
    return out


def xyxy_to_normalized(
    boxes: NDArray[np.floating[Any]],
    img_w: int,
    img_h: int,
) -> NDArray[np.floating[Any]]:
    """Convert ``(N, 4)`` xyxy boxes to normalized YOLO ``[cx, cy, w, h]``.

    Parameters
    ----------
    boxes : ndarray, shape ``(N, 4)``
        Absolute-pixel xyxy boxes.
    img_w : int
        Image width in pixels.
    img_h : int
        Image height in pixels.

    Returns
    -------
    ndarray, shape ``(N, 4)``
        Normalized ``[cx, cy, w, h]`` in ``[0, 1]``.
    """
    if img_w <= 0 or img_h <= 0:
        msg = f"img_w and img_h must be positive integers, got img_w={img_w}, img_h={img_h}"
        raise ValueError(msg)
    boxes = np.asarray(boxes, dtype=np.float64)
    if boxes.ndim == 1:
        boxes = boxes.reshape(1, 4)
    if boxes.shape[0] == 0:
        return np.empty((0, 4), dtype=np.float64)
    cxcywh = xyxy_to_cxcywh(boxes)
    cxcywh[:, 0] /= img_w
    cxcywh[:, 1] /= img_h
    cxcywh[:, 2] /= img_w
    cxcywh[:, 3] /= img_h
    return cxcywh


def normalized_to_xyxy(
    boxes: NDArray[np.floating[Any]],
    img_w: int,
    img_h: int,
) -> NDArray[np.floating[Any]]:
    """Convert ``(N, 4)`` normalized YOLO boxes to absolute-pixel xyxy.

    Parameters
    ----------
    boxes : ndarray, shape ``(N, 4)``
        Normalized ``[cx, cy, w, h]`` in ``[0, 1]``.
    img_w : int
        Image width in pixels.
    img_h : int
        Image height in pixels.

    Returns
    -------
    ndarray, shape ``(N, 4)``
        Absolute-pixel xyxy boxes.
    """
    if img_w <= 0 or img_h <= 0:
        msg = f"img_w and img_h must be positive integers, got img_w={img_w}, img_h={img_h}"
        raise ValueError(msg)
    boxes = np.asarray(boxes, dtype=np.float64)
    if boxes.ndim == 1:
        boxes = boxes.reshape(1, 4)
    if boxes.shape[0] == 0:
        return np.empty((0, 4), dtype=np.float64)
    denorm = boxes.copy()
    denorm[:, 0] *= img_w
    denorm[:, 1] *= img_h
    denorm[:, 2] *= img_w
    denorm[:, 3] *= img_h
    return cxcywh_to_xyxy(denorm)


# ---------------------------------------------------------------------------
# Dataset schema translators
# ---------------------------------------------------------------------------


def coco_to_yolo(
    coco: COCODataset,
    output_dir: Path | str,
    *,
    category_map: dict[int, int] | None = None,
) -> list[Path]:
    """Convert a COCO dataset to YOLO txt files.

    Parameters
    ----------
    coco : COCODataset
        Validated COCO dataset.
    output_dir : Path | str
        Directory for output ``.txt`` files (one per image).
    category_map : dict[int, int] | None
        Optional mapping from COCO category ID → YOLO class index.
        If ``None``, a zero-based mapping is built from ``coco.categories``.

    Returns
    -------
    list[Path]
        Paths of the written label files.

    Raises
    ------
    NotADirectoryError
        If ``output_dir`` is an existing file.
    """
    output_dir = Path(output_dir)
    if output_dir.is_file():
        msg = f"output_dir cannot be an existing file: {output_dir}"
        raise NotADirectoryError(msg)
    output_dir.mkdir(parents=True, exist_ok=True)

    if category_map is None:
        category_map = {c.id: i for i, c in enumerate(sorted(coco.categories, key=lambda c: c.id))}

    {img.id: img for img in coco.images}
    anns_by_image: dict[int, list[COCOAnnotation]] = {}
    for ann in coco.annotations:
        anns_by_image.setdefault(ann.image_id, []).append(ann)

    written: list[Path] = []
    for img in coco.images:
        stem = Path(img.file_name).stem
        txt_path = output_dir / f"{stem}.txt"
        lines: list[str] = []
        for ann in anns_by_image.get(img.id, []):
            cls_id = category_map.get(ann.category_id, ann.category_id)
            x, y, w, h = ann.bbox
            cx = (x + w / 2) / img.width
            cy = (y + h / 2) / img.height
            nw = w / img.width
            nh = h / img.height
            lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
        txt_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        written.append(txt_path)
    return written


def yolo_to_coco(
    label_dir: Path | str,
    image_sizes: dict[str, tuple[int, int]],
    category_names: Sequence[str],
) -> COCODataset:
    """Convert YOLO txt labels to a COCO dataset object.

    Parameters
    ----------
    label_dir : Path | str
        Directory containing ``.txt`` label files.
    image_sizes : dict[str, tuple[int, int]]
        Mapping of image stem → ``(width, height)``; both dimensions must be positive.
    category_names : Sequence[str]
        Ordered list of category names (index = class id).

    Returns
    -------
    COCODataset
        Validated COCO dataset.
    """
    if not category_names:
        raise ValueError("category_names must not be empty")
    for stem, (width, height) in image_sizes.items():
        if width <= 0 or height <= 0:
            raise ValueError(f"Image {stem!r} must have positive width and height")
    label_dir = Path(label_dir)
    images: list[COCOImage] = []
    annotations: list[COCOAnnotation] = []
    categories = [COCOCategory(id=i, name=name) for i, name in enumerate(category_names)]
    ann_id = 1
    for img_id, (stem, (w, h)) in enumerate(sorted(image_sizes.items()), start=1):
        images.append(COCOImage(id=img_id, file_name=f"{stem}.jpg", width=w, height=h))
        txt_path = label_dir / f"{stem}.txt"
        if not txt_path.exists():
            continue
        for line in txt_path.read_text(encoding="utf-8").strip().splitlines():
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cls_id = int(parts[0])
            cx, cy, nw, nh = (float(p) for p in parts[1:])
            abs_w = nw * w
            abs_h = nh * h
            abs_x = cx * w - abs_w / 2
            abs_y = cy * h - abs_h / 2
            annotations.append(
                COCOAnnotation(
                    id=ann_id,
                    image_id=img_id,
                    category_id=cls_id,
                    bbox=[abs_x, abs_y, abs_w, abs_h],
                    area=abs_w * abs_h,
                )
            )
            ann_id += 1

    return COCODataset(images=images, annotations=annotations, categories=categories)


def kitti_to_coco(
    label_dir: Path | str,
    image_sizes: dict[str, tuple[int, int]],
    category_names: Sequence[str] | None = None,
) -> COCODataset:
    """Convert KITTI 2D detection labels to a COCO dataset object.

    Parameters
    ----------
    label_dir : Path | str
        Directory containing ``.txt`` KITTI label files.
    image_sizes : dict[str, tuple[int, int]]
        Mapping of image stem ``(e.g. \"000001\")`` → ``(width, height)``.
    category_names : Sequence[str] | None, default None
        Ordered list of category names (index = class id). If ``None``, category
        names are discovered from the label files alphabetically.

    Returns
    -------
    COCODataset
        Validated COCO dataset.
    """
    label_dir = Path(label_dir)
    if not category_names:
        # Discover category names from label files
        all_types: set[str] = set()
        for txt_path in sorted(label_dir.glob("*.txt")):
            for line in txt_path.read_text(encoding="utf-8").strip().splitlines():
                if not line.strip():
                    continue
                parts = line.strip().split()
                if len(parts) < 8:
                    continue
                all_types.add(parts[0])
        category_names = sorted(all_types) if all_types else []
    if not category_names:
        raise ValueError("category_names must not be empty after discovering from labels")

    name_to_id = {name: i for i, name in enumerate(category_names)}
    categories = [COCOCategory(id=i, name=name) for i, name in enumerate(category_names)]

    if not image_sizes:
        raise ValueError("image_sizes must not be empty")

    images: list[COCOImage] = []
    annotations: list[COCOAnnotation] = []
    ann_id = 1

    for img_id, (stem, (w, h)) in enumerate(sorted(image_sizes.items()), start=1):
        if w <= 0 or h <= 0:
            msg = f"Image {stem!r} must have positive width and height"
            raise ValueError(msg)
        images.append(COCOImage(id=img_id, file_name=f"{stem}.jpg", width=w, height=h))
        txt_path = label_dir / f"{stem}.txt"
        if not txt_path.exists():
            continue
        for line in txt_path.read_text(encoding="utf-8").strip().splitlines():
            if not line.strip():
                continue
            parts = line.strip().split()
            if len(parts) < 8:
                continue
            box_type = parts[0]
            # truncated = float(parts[1])  # optional, not used in COCO
            # occluded = int(parts[2])       # optional
            # alpha = float(parts[3])        # optional
            bbox_left = float(parts[4])
            bbox_top = float(parts[5])
            bbox_right = float(parts[6])
            bbox_bottom = float(parts[7])

            if box_type not in name_to_id:
                # Skip categories not in category_names, including DontCare unless requested
                continue

            if bbox_left < 0 or bbox_top < 0 or bbox_right < 0 or bbox_bottom < 0:
                msg = "KITTI 2D bounding box coordinates must be non-negative"
                raise ValueError(msg)

            category_id = name_to_id[box_type]
            iscrowd = 1 if box_type == "DontCare" else 0

            # Convert xyxy to xywh
            left = bbox_left
            top = bbox_top
            width = bbox_right - bbox_left
            height = bbox_bottom - bbox_top

            if width <= 0 or height <= 0:
                continue

            area = width * height

            annotations.append(
                COCOAnnotation(
                    id=ann_id,
                    image_id=img_id,
                    category_id=category_id,
                    bbox=[left, top, width, height],
                    area=area,
                    iscrowd=iscrowd,
                )
            )
            ann_id += 1

    return COCODataset(images=images, annotations=annotations, categories=categories)


def coco_to_kitti(
    coco: COCODataset,
    output_dir: Path | str,
    default_occluded: int = 0,
    default_truncated: float = 0.0,
) -> list[Path]:
    """Convert a COCO dataset to KITTI 2D detection labels.

    Parameters
    ----------
    coco : COCODataset
        Validated COCO dataset.
    output_dir : Path | str
        Directory for output ``.txt`` files (one per image).
    default_occluded : int, default 0
        Default occluded flag (0-3).
    default_truncated : float, default 0.0
        Default truncated flag [0.0, 1.0].

    Returns
    -------
    list[Path]
        Paths of the written label files.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cat_lookup: dict[int, str] = {c.id: c.name for c in coco.categories}
    anns_by_image: dict[int, list[COCOAnnotation]] = {}
    for ann in coco.annotations:
        anns_by_image.setdefault(ann.image_id, []).append(ann)

    written: list[Path] = []
    for img in coco.images:
        stem = Path(img.file_name).stem
        txt_path = output_dir / f"{stem}.txt"
        lines: list[str] = []
        for ann in anns_by_image.get(img.id, []):
            cls_name = cat_lookup.get(ann.category_id, "DontCare")
            x, y, w, h = ann.bbox
            # COCO xywh → KITTI xyxy
            x_min = x
            y_min = y
            x_max = x + w
            y_max = y + h

            # 3D attributes default to 0.0
            truncated = default_truncated
            occluded = default_occluded
            alpha = 0.0
            height_3d = 0.0
            width_3d = 0.0
            length_3d = 0.0
            loc_x = 0.0
            loc_y = 0.0
            loc_z = 0.0
            rot_y = 0.0

            line = (
                f"{cls_name} {truncated:.6f} {occluded} {alpha:.6f} "
                f"{x_min:.6f} {y_min:.6f} {x_max:.6f} {y_max:.6f} "
                f"{height_3d:.6f} {width_3d:.6f} {length_3d:.6f} "
                f"{loc_x:.6f} {loc_y:.6f} {loc_z:.6f} {rot_y:.6f}"
            )
            lines.append(line)
        txt_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        written.append(txt_path)
    return written


def cvat_to_coco(
    xml_content_or_path: str | Path,
    category_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Convert CVAT XML 1.1 image annotations to COCO JSON format.

    Parameters
    ----------
    xml_content_or_path : str | Path
        Path to a CVAT XML file, or a string containing valid CVAT XML content.
    category_names : Sequence[str] | None
        Ordered category names with 1-based IDs. If omitted, category names are
        discovered from box labels and sorted alphabetically.

    Returns
    -------
    dict[str, Any]
        A validated COCO dataset with ``images``, ``annotations``, and ``categories``.

    Raises
    ------
    ValueError
        If ``category_names`` is provided and a box contains an unknown label.
    xml.etree.ElementTree.ParseError
        If the supplied XML is malformed.
    """
    if isinstance(xml_content_or_path, Path):
        root = ET.parse(xml_content_or_path).getroot()
    else:
        try:
            is_file = Path(xml_content_or_path).is_file()
        except OSError:
            is_file = False
        root = (
            ET.parse(xml_content_or_path).getroot()
            if is_file
            else ET.fromstring(xml_content_or_path)
        )

    image_elements = root.findall("image")
    if category_names is None:
        names = sorted(
            {box.attrib["label"] for image in image_elements for box in image.findall("box")}
        )
    else:
        names = list(category_names)

    name_to_id = {name: category_id for category_id, name in enumerate(names, start=1)}
    categories = [
        COCOCategory(id=category_id, name=name) for category_id, name in enumerate(names, start=1)
    ]
    images: list[COCOImage] = []
    annotations: list[COCOAnnotation] = []
    annotation_id = 1

    for image_element in image_elements:
        image = COCOImage(
            id=int(image_element.attrib["id"]),
            file_name=image_element.attrib["name"],
            width=int(image_element.attrib["width"]),
            height=int(image_element.attrib["height"]),
        )
        images.append(image)

        for box in image_element.findall("box"):
            label = box.attrib["label"]
            if label not in name_to_id:
                msg = f"Unknown CVAT label {label!r}; expected one of {names!r}"
                raise ValueError(msg)

            x = float(box.attrib["xtl"])
            y = float(box.attrib["ytl"])
            width = float(box.attrib["xbr"]) - x
            height = float(box.attrib["ybr"]) - y
            annotations.append(
                COCOAnnotation(
                    id=annotation_id,
                    image_id=image.id,
                    category_id=name_to_id[label],
                    bbox=[x, y, width, height],
                    area=width * height,
                )
            )
            annotation_id += 1

    dataset = COCODataset(images=images, annotations=annotations, categories=categories)
    return dataset.model_dump(mode="json")


def _labelme_bbox(shape: dict[str, Any]) -> list[float]:
    """Return a COCO xywh box for a supported LabelMe shape."""
    shape_type = shape.get("shape_type")
    raw_points = shape.get("points")
    if not isinstance(raw_points, list):
        raise TypeError("LabelMe shape points must be a list")

    try:
        points = [(float(point[0]), float(point[1])) for point in raw_points]
    except (IndexError, TypeError, ValueError) as exc:
        raise ValueError("LabelMe shape points must contain numeric x/y pairs") from exc

    if shape_type == "rectangle":
        if len(points) != 2:
            raise ValueError("LabelMe rectangle shapes must contain exactly two points")
    elif shape_type == "polygon":
        if len(points) < 3:
            raise ValueError("LabelMe polygon shapes must contain at least three points")
    else:
        raise ValueError(f"Unsupported LabelMe shape type: {shape_type!r}")

    x_values = [point[0] for point in points]
    y_values = [point[1] for point in points]
    min_x = min(x_values)
    min_y = min(y_values)
    return [min_x, min_y, max(x_values) - min_x, max(y_values) - min_y]


def labelme_to_coco(
    labelme_dir_or_file: str | Path,
    categories: list[str] | None = None,
) -> COCODataset:
    """Convert LabelMe JSON annotation file(s) to a validated COCO dataset.

    Parameters
    ----------
    labelme_dir_or_file : str | Path
        Path to one LabelMe JSON file or a directory containing JSON files.
    categories : list[str] | None
        Ordered category names with 1-based IDs. If omitted, labels are
        discovered across all input files and sorted alphabetically.

    Returns
    -------
    COCODataset
        Validated COCO dataset containing images, annotations, and categories.

    Raises
    ------
    FileNotFoundError
        If the input path does not exist.
    ValueError
        If the input is not a JSON file or directory, image metadata is invalid,
        a shape is malformed or unsupported, or an explicit category is missing.
    """
    input_path = Path(labelme_dir_or_file)
    if not input_path.exists():
        raise FileNotFoundError(input_path)

    if input_path.is_file():
        if input_path.suffix.lower() != ".json":
            raise ValueError(f"Expected a LabelMe JSON file, got: {input_path}")
        json_paths = [input_path]
    elif input_path.is_dir():
        json_paths = sorted(
            path
            for path in input_path.iterdir()
            if path.is_file() and path.suffix.lower() == ".json"
        )
    else:
        raise ValueError(f"Expected a LabelMe JSON file or directory, got: {input_path}")

    if not json_paths:
        return COCODataset(images=[], annotations=[], categories=[])

    documents: list[tuple[Path, dict[str, Any]]] = []
    discovered_labels: set[str] = set()
    for json_path in json_paths:
        document: dict[str, Any] = json.loads(json_path.read_text(encoding="utf-8"))
        shapes = document.get("shapes", [])
        if not isinstance(shapes, list):
            raise TypeError(f"LabelMe shapes must be a list in {json_path}")
        for shape in shapes:
            if not isinstance(shape, dict):
                raise TypeError(f"Each LabelMe shape must be an object in {json_path}")
            label = shape.get("label")
            if not isinstance(label, str) or not label:
                raise ValueError(f"Each LabelMe shape must have a non-empty label in {json_path}")
            discovered_labels.add(label)
        documents.append((json_path, document))

    category_names = sorted(discovered_labels) if categories is None else list(categories)
    name_to_id = {name: category_id for category_id, name in enumerate(category_names, start=1)}
    coco_categories = [
        COCOCategory(id=category_id, name=name)
        for category_id, name in enumerate(category_names, start=1)
    ]

    images: list[COCOImage] = []
    annotations: list[COCOAnnotation] = []
    annotation_id = 1
    for image_id, (json_path, document) in enumerate(documents, start=1):
        image_path = document.get("imagePath")
        if not isinstance(image_path, str) or not image_path:
            raise ValueError(f"Missing or invalid imagePath in {json_path}")

        width = document.get("imageWidth")
        height = document.get("imageHeight")
        if not isinstance(width, int) or not isinstance(height, int) or width <= 0 or height <= 0:
            raise ValueError(f"imageWidth and imageHeight must be positive integers in {json_path}")

        images.append(COCOImage(id=image_id, file_name=image_path, width=width, height=height))
        for shape in document.get("shapes", []):
            label = shape["label"]
            if label not in name_to_id:
                raise ValueError(f"Label {label!r} not in categories")
            bbox = _labelme_bbox(shape)
            annotations.append(
                COCOAnnotation(
                    id=annotation_id,
                    image_id=image_id,
                    category_id=name_to_id[label],
                    bbox=bbox,
                    area=bbox[2] * bbox[3],
                )
            )
            annotation_id += 1

    return COCODataset(images=images, annotations=annotations, categories=coco_categories)


def coco_to_labelme(
    coco: COCODataset,
    output_dir: Path | str,
    *,
    version: str = "5.0.1",
) -> list[Path]:
    """Write one LabelMe rectangle annotation file per COCO image.

    Parameters
    ----------
    coco : COCODataset
        Dataset with absolute pixel boxes in xywh format.
    output_dir : Path or str
        Destination directory, created if missing.
    version : str, optional
        LabelMe version recorded in each document.

    Returns
    -------
    list[Path]
        JSON paths in input image order, including images without annotations.

    Raises
    ------
    NotADirectoryError
        If the destination exists and is not a directory.
    ValueError
        If image stems collide or an annotation references an unknown category.

    Examples
    --------
    >>> from tempfile import TemporaryDirectory
    >>> with TemporaryDirectory() as directory:
    ...     coco_to_labelme(COCODataset(images=[], annotations=[], categories=[]), directory)
    []
    """
    output_dir = Path(output_dir)
    if output_dir.exists() and not output_dir.is_dir():
        raise NotADirectoryError(output_dir)

    paths = [output_dir / (Path(image.file_name).stem + ".json") for image in coco.images]
    if len(set(paths)) != len(paths):
        raise ValueError("Image filenames collide after conversion to LabelMe JSON paths")

    names = {category.id: category.name for category in coco.categories}
    shapes: dict[int, list[dict[str, Any]]] = {}
    for ann in coco.annotations:
        if ann.category_id not in names:
            raise ValueError(f"Unknown category_id {ann.category_id} in annotation {ann.id}")
        x, y, w, h = ann.bbox
        shapes.setdefault(ann.image_id, []).append(
            {
                "label": names[ann.category_id],
                "points": [[x, y], [x + w, y + h]],
                "group_id": None,
                "shape_type": "rectangle",
                "flags": {},
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    for image, path in zip(coco.images, paths, strict=True):
        document: dict[str, Any] = {
            "version": version,
            "flags": {},
            "shapes": shapes.get(image.id, []),
            "imagePath": image.file_name,
            "imageData": None,
            "imageHeight": image.height,
            "imageWidth": image.width,
        }
        path.write_text(json.dumps(document, indent=2, ensure_ascii=False), encoding="utf-8")
    return paths


def coco_to_voc(
    coco: COCODataset,
    output_dir: Path | str,
) -> list[Path]:
    """Convert a COCO dataset to Pascal VOC XML files.

    Parameters
    ----------
    coco : COCODataset
        Validated COCO dataset.
    output_dir : Path | str
        Directory for output ``.xml`` files.

    Returns
    -------
    list[Path]
        Paths of the written XML files.

    Raises
    ------
    NotADirectoryError
        If ``output_dir`` is an existing file.
    """
    output_dir = Path(output_dir)
    if output_dir.is_file():
        msg = f"output_dir cannot be an existing file: {output_dir}"
        raise NotADirectoryError(msg)
    output_dir.mkdir(parents=True, exist_ok=True)

    cat_lookup: dict[int, str] = {c.id: c.name for c in coco.categories}
    anns_by_image: dict[int, list[COCOAnnotation]] = {}
    for ann in coco.annotations:
        anns_by_image.setdefault(ann.image_id, []).append(ann)

    written: list[Path] = []
    for img in coco.images:
        root = ET.Element("annotation")
        ET.SubElement(root, "filename").text = img.file_name

        size_el = ET.SubElement(root, "size")
        ET.SubElement(size_el, "width").text = str(img.width)
        ET.SubElement(size_el, "height").text = str(img.height)
        ET.SubElement(size_el, "depth").text = "3"

        for ann in anns_by_image.get(img.id, []):
            obj = ET.SubElement(root, "object")
            ET.SubElement(obj, "name").text = cat_lookup.get(ann.category_id, "unknown")
            ET.SubElement(obj, "difficult").text = "0"
            bndbox = ET.SubElement(obj, "bndbox")
            x, y, w, h = ann.bbox
            ET.SubElement(bndbox, "xmin").text = str(round(x))
            ET.SubElement(bndbox, "ymin").text = str(round(y))
            ET.SubElement(bndbox, "xmax").text = str(round(x + w))
            ET.SubElement(bndbox, "ymax").text = str(round(y + h))

        xml_str = minidom.parseString(ET.tostring(root, encoding="unicode")).toprettyxml(
            indent="  "
        )
        stem = Path(img.file_name).stem
        xml_path = output_dir / f"{stem}.xml"
        xml_path.write_text(xml_str, encoding="utf-8")
        written.append(xml_path)
    return written


def _safe_int(el: ET.Element | None, tag: str, default: int = 0) -> int:
    if el is None:
        return default
    child = el.find(tag)
    if child is None or child.text is None:
        return default
    try:
        return int(child.text)
    except ValueError:
        return default


def _safe_float(el: ET.Element | None, tag: str, default: float = 0.0) -> float:
    if el is None:
        return default
    child = el.find(tag)
    if child is None or child.text is None:
        return default
    try:
        return float(child.text)
    except ValueError:
        return default


def voc_to_coco(
    xml_dir: Path | str,
    category_names: Sequence[str],
) -> COCODataset:
    """Convert Pascal VOC XML files to a COCO dataset object.

    Parameters
    ----------
    xml_dir : Path | str
        Directory containing ``.xml`` annotation files.
    category_names : Sequence[str]
        Ordered list of category names. The name in VOC ``<name>`` is looked up
        here to determine the ``category_id``.

    Returns
    -------
    COCODataset
        Validated COCO dataset.
    """
    if not category_names:
        raise ValueError("category_names must not be empty")
    xml_dir = Path(xml_dir)
    name_to_id = {name: i for i, name in enumerate(category_names)}
    categories = [COCOCategory(id=i, name=name) for i, name in enumerate(category_names)]

    images: list[COCOImage] = []
    annotations: list[COCOAnnotation] = []
    ann_id = 1

    for img_id, xml_path in enumerate(sorted(xml_dir.glob("*.xml")), start=1):
        tree = ET.parse(xml_path)
        root_el = tree.getroot()

        filename_el = root_el.find("filename")
        filename = filename_el.text if filename_el is not None and filename_el.text else ""

        size_el = root_el.find("size")
        w = _safe_int(size_el, "width")
        h = _safe_int(size_el, "height")

        images.append(COCOImage(id=img_id, file_name=filename, width=w, height=h))

        for obj in root_el.findall("object"):
            name_el = obj.find("name")
            name = name_el.text if name_el is not None and name_el.text else "unknown"
            cat_id = name_to_id.get(name, 0)

            bndbox = obj.find("bndbox")
            if bndbox is None:
                continue
            xmin = _safe_float(bndbox, "xmin")
            ymin = _safe_float(bndbox, "ymin")
            xmax = _safe_float(bndbox, "xmax")
            ymax = _safe_float(bndbox, "ymax")

            bw = xmax - xmin
            bh = ymax - ymin
            annotations.append(
                COCOAnnotation(
                    id=ann_id,
                    image_id=img_id,
                    category_id=cat_id,
                    bbox=[xmin, ymin, bw, bh],
                    area=bw * bh,
                )
            )
            ann_id += 1

    return COCODataset(images=images, annotations=annotations, categories=categories)


def voc_to_yolo(
    xml_dir: Path | str,
    output_dir: Path | str,
    category_names: Sequence[str],
) -> list[Path]:
    """Convert Pascal VOC XML annotations to YOLO txt labels.

    Parameters
    ----------
    xml_dir : Path | str
        Directory containing ``.xml`` annotation files.
    output_dir : Path | str
        Directory for output ``.txt`` label files.
    category_names : Sequence[str]
        Ordered list of category names (index = class id).

    Returns
    -------
    list[Path]
        Paths of the written label files.
    """
    coco = voc_to_coco(xml_dir, category_names)
    return coco_to_yolo(coco, output_dir)


def yolo_to_voc(
    label_dir: Path | str,
    output_dir: Path | str,
    image_sizes: dict[str, tuple[int, int]],
    category_names: Sequence[str],
) -> list[Path]:
    """Convert YOLO txt labels to Pascal VOC XML annotations.

    Parameters
    ----------
    label_dir : Path | str
        Directory containing ``.txt`` label files.
    output_dir : Path | str
        Directory for output ``.xml`` files.
    image_sizes : dict[str, tuple[int, int]]
        Mapping of image stem → ``(width, height)``.
    category_names : Sequence[str]
        Ordered list of category names (index = class id).

    Returns
    -------
    list[Path]
        Paths of the written XML files.
    """
    coco = yolo_to_coco(label_dir, image_sizes, category_names)
    return coco_to_voc(coco, output_dir)


def validate_coco_file(path: Path | str) -> COCODataset:
    """Load and validate a COCO JSON file.

    Parameters
    ----------
    path : Path | str
        Path to the COCO JSON file.

    Returns
    -------
    COCODataset
        Validated COCO dataset.

    Raises
    ------
    pydantic.ValidationError
        If the JSON does not match the expected schema.
    """
    path = Path(path)
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return COCODataset(**data)
