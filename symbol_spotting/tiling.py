"""Tiling of a large sheet and merging of per-tile detections. Pure numpy, no torch."""

from __future__ import annotations

import numpy as np

Box = tuple[int, int, int, int]


def _starts(size: int, tile: int, step: int) -> list[int]:
    if size <= tile:
        return [0]
    starts = list(range(0, size - tile, step))
    starts.append(size - tile)
    return starts


def make_tiles(width: int, height: int, tile: int, overlap: float) -> list[Box]:
    """Return tile rectangles (x1, y1, x2, y2) covering the sheet; the last row/column is snapped
    to the border so every tile has the full size unless the sheet itself is smaller."""
    if not 0 <= overlap < 1:
        raise ValueError(f"overlap must be in [0, 1), got {overlap}")
    step = max(1, int(tile * (1 - overlap)))
    return [
        (x, y, min(x + tile, width), min(y + tile, height))
        for y in _starts(height, tile, step)
        for x in _starts(width, tile, step)
    ]


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU of xyxy boxes, shape (len(a), len(b))."""
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(axis=2)
    area_a = (a[:, 2:] - a[:, :2]).prod(axis=1)
    area_b = (b[:, 2:] - b[:, :2]).prod(axis=1)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def nms_per_class(boxes: np.ndarray, scores: np.ndarray, cls: np.ndarray, iou: float) -> np.ndarray:
    """Greedy NMS done separately for each class. Returns indices of kept boxes."""
    boxes, scores, cls = np.asarray(boxes, float), np.asarray(scores, float), np.asarray(cls)
    keep: list[int] = []
    for c in np.unique(cls):
        idx = np.flatnonzero(cls == c)
        idx = idx[np.argsort(-scores[idx], kind="stable")]
        while idx.size:
            best, idx = idx[0], idx[1:]
            keep.append(int(best))
            if idx.size:
                idx = idx[box_iou(boxes[best], boxes[idx])[0] < iou]
    return np.array(sorted(keep), dtype=int)


def drop_edge_boxes(
    boxes: np.ndarray, tile: Box, sheet_w: int, sheet_h: int, margin: int = 2
) -> np.ndarray:
    """Mask of boxes to keep: a box touching an inner tile edge is likely cut, and with overlap the
    neighbouring tile sees the whole symbol. Edges lying on the sheet border are not inner."""
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    tx1, ty1, tx2, ty2 = tile
    cut = np.zeros(len(boxes), dtype=bool)
    if tx1 > 0:
        cut |= boxes[:, 0] <= tx1 + margin
    if ty1 > 0:
        cut |= boxes[:, 1] <= ty1 + margin
    if tx2 < sheet_w:
        cut |= boxes[:, 2] >= tx2 - margin
    if ty2 < sheet_h:
        cut |= boxes[:, 3] >= ty2 - margin
    return ~cut


def centers_in_region(boxes: np.ndarray, region: Box) -> np.ndarray:
    """Mask of boxes whose centre lies inside the region."""
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    cy = (boxes[:, 1] + boxes[:, 3]) / 2
    x1, y1, x2, y2 = region
    return (cx >= x1) & (cx <= x2) & (cy >= y1) & (cy <= y2)
