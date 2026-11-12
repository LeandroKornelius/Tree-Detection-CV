"""
Ground-truth loaders. Every source is converted to the common `GroundTruth`
(list of bbox-cropped crown masks), so evaluation never needs to know the dataset.

Coordinates: boxes and polygons follow the usual (x = column, y = row) convention
of the annotation formats; everything inside `GroundTruth` is (row, col).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
from skimage.draw import polygon as draw_polygon

from ..types.ground_truth import GroundTruth, GTCrown


def _clip_bbox(r0, c0, r1, c1, shape) -> tuple[int, int, int, int] | None:
    h, w = shape
    r0, c0 = max(0, int(np.floor(r0))), max(0, int(np.floor(c0)))
    r1, c1 = min(h, int(np.ceil(r1))), min(w, int(np.ceil(c1)))
    return (r0, c0, r1, c1) if r1 > r0 and c1 > c0 else None


def _polygon_crop(polys_xy: Sequence[np.ndarray], shape) -> GTCrown | None:
    """Rasterises one crown (possibly multi-part) directly into its bbox crop."""
    pts = np.concatenate([np.asarray(p, float).reshape(-1, 2) for p in polys_xy])
    bbox = _clip_bbox(pts[:, 1].min(), pts[:, 0].min(), pts[:, 1].max() + 1,
                      pts[:, 0].max() + 1, shape)
    if bbox is None:
        return None
    r0, c0, r1, c1 = bbox
    mask = np.zeros((r1 - r0, c1 - c0), dtype=bool)
    for p in polys_xy:
        p = np.asarray(p, float).reshape(-1, 2)
        rr, cc = draw_polygon(p[:, 1] - r0, p[:, 0] - c0, shape=mask.shape)
        mask[rr, cc] = True
    return GTCrown(bbox=bbox, mask=mask, is_box=False) if mask.any() else None


def gt_from_boxes(
    boxes_xyxy: Iterable[Sequence[float]],
    image_shape: tuple[int, int],
    exhaustive: bool = True,
) -> GroundTruth:
    """Boxes as (xmin, ymin, xmax, ymax) in pixels; max treated as exclusive."""
    crowns = []
    for xmin, ymin, xmax, ymax in boxes_xyxy:
        bbox = _clip_bbox(ymin, xmin, ymax, xmax, image_shape)
        if bbox is not None:
            r0, c0, r1, c1 = bbox
            crowns.append(
                GTCrown(bbox=bbox, mask=np.ones((r1 - r0, c1 - c0), bool), is_box=True)
            )
    return GroundTruth(crowns=crowns, image_shape=tuple(image_shape), exhaustive=exhaustive)


def load_neon_xml(
    xml_path: str | Path,
    image_shape: tuple[int, int] | None = None,
    exhaustive: bool = True,
) -> GroundTruth:
    """
    NeonTreeEvaluation annotation (Pascal VOC XML, one <object><bndbox> per tree).
    The image size is read from <size> when `image_shape` is not given.
    """
    root = ET.parse(xml_path).getroot()
    if image_shape is None:
        size = root.find("size")
        image_shape = (int(size.findtext("height")), int(size.findtext("width")))
    boxes = []
    for obj in root.iter("object"):
        bb = obj.find("bndbox")
        boxes.append([float(bb.findtext(t)) for t in ("xmin", "ymin", "xmax", "ymax")])
    return gt_from_boxes(boxes, image_shape, exhaustive)


def gt_from_polygons(
    polygons_xy: Iterable[np.ndarray | Sequence[np.ndarray]],
    image_shape: tuple[int, int],
    ignore_polygons_xy: Iterable[np.ndarray] = (),
    exhaustive: bool = True,
) -> GroundTruth:
    """
    One entry per crown: an (n, 2) array of (x, y) vertices, or a list of such arrays
    for multi-part crowns. `ignore_polygons_xy` are rasterised into `ignore_mask`.
    """
    crowns = []
    for poly in polygons_xy:
        parts = poly if isinstance(poly, (list, tuple)) else [poly]
        crown = _polygon_crop(parts, image_shape)
        if crown is not None:
            crowns.append(crown)

    ignore = None
    ignore_polygons_xy = list(ignore_polygons_xy)
    if ignore_polygons_xy:
        ignore = np.zeros(image_shape, dtype=bool)
        for p in ignore_polygons_xy:
            p = np.asarray(p, float).reshape(-1, 2)
            rr, cc = draw_polygon(p[:, 1], p[:, 0], shape=image_shape)
            ignore[rr, cc] = True
    return GroundTruth(
        crowns=crowns, image_shape=tuple(image_shape), ignore_mask=ignore, exhaustive=exhaustive
    )


def gt_from_coco(
    annotations: Iterable[dict],
    image_shape: tuple[int, int],
    tree_category_ids: Iterable[int],
    ignore_category_ids: Iterable[int] = (),
    exhaustive: bool = True,
) -> GroundTruth:
    """
    COCO-style annotations of ONE image (e.g. OAM-TCD). `segmentation` must be the
    polygon form: a list of flat [x1, y1, x2, y2, ...] lists. RLE is not supported
    (it would need pycocotools). Categories in `ignore_category_ids` (group canopy)
    go to `ignore_mask`; other categories are skipped.
    """
    tree_ids, ignore_ids = set(tree_category_ids), set(ignore_category_ids)
    crowns_xy, ignore_xy = [], []
    for ann in annotations:
        seg = ann.get("segmentation")
        if isinstance(seg, dict):
            raise NotImplementedError("RLE segmentation is not supported; use polygons.")
        parts = [np.asarray(s, float).reshape(-1, 2) for s in seg or [] if len(s) >= 6]
        if not parts:
            continue
        if ann["category_id"] in tree_ids:
            crowns_xy.append(parts)
        elif ann["category_id"] in ignore_ids:
            ignore_xy.extend(parts)
    return gt_from_polygons(crowns_xy, image_shape, ignore_xy, exhaustive)


def gt_from_instance_mask(instances: np.ndarray, exhaustive: bool = True) -> GroundTruth:
    """Instance label image (0 = background) -> GroundTruth. Handy for tests."""
    from scipy import ndimage as ndi

    crowns = []
    for lab, sl in enumerate(ndi.find_objects(instances), start=1):
        if sl is None:
            continue
        mask = instances[sl] == lab
        bbox = (sl[0].start, sl[1].start, sl[0].stop, sl[1].stop)
        crowns.append(GTCrown(bbox=bbox, mask=mask, is_box=False))
    return GroundTruth(crowns=crowns, image_shape=instances.shape, exhaustive=exhaustive)
