"""Precision / recall per legend_id with greedy IoU matching."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from symbol_spotting.tiling import box_iou

Pred = tuple[str, Sequence[float], float]  # legend_id, xyxy, score
Gt = tuple[str, Sequence[float]]  # legend_id, xyxy


def _ratio(a: int, b: int) -> float:
    return a / b if b else 0.0


def _match(pred_boxes: np.ndarray, scores: np.ndarray, gt_boxes: np.ndarray, iou_thr: float):
    """Greedy matching in descending score order; each gt is matched at most once."""
    if not len(pred_boxes):
        return 0, 0
    if not len(gt_boxes):
        return 0, len(pred_boxes)
    iou = box_iou(pred_boxes, gt_boxes)
    used = np.zeros(len(gt_boxes), dtype=bool)
    tp = 0
    for i in np.argsort(-scores, kind="stable"):
        cand = np.where(used, -1.0, iou[i])
        j = int(np.argmax(cand))
        if cand[j] >= iou_thr:
            used[j] = True
            tp += 1
    return tp, len(pred_boxes) - tp


def evaluate(
    preds: Sequence[Pred], gts: Sequence[Gt], legend_ids: Sequence[str], iou_thr: float = 0.5
) -> dict:
    """Return {"per_class": {legend_id: {tp, fp, fn, precision, recall, f1}}, "macro": {...}}."""
    per_class = {}
    for lid in legend_ids:
        p = [x for x in preds if x[0] == lid]
        g = np.array([x[1] for x in gts if x[0] == lid], dtype=float).reshape(-1, 4)
        pb = np.array([x[1] for x in p], dtype=float).reshape(-1, 4)
        ps = np.array([x[2] for x in p], dtype=float)
        tp, fp = _match(pb, ps, g, iou_thr)
        fn = len(g) - tp
        prec, rec = _ratio(tp, tp + fp), _ratio(tp, tp + fn)
        per_class[lid] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": prec,
            "recall": rec,
            "f1": _ratio(2 * prec * rec, prec + rec) if prec + rec else 0.0,
        }
    n = len(per_class)
    macro = {
        k: (sum(c[k] for c in per_class.values()) / n if n else 0.0)
        for k in ("precision", "recall", "f1")
    }
    return {"iou_thr": iou_thr, "per_class": per_class, "macro": macro}
