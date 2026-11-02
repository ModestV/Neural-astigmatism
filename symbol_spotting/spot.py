"""Find legend symbols on a drawing sheet with YOLOE-26 visual prompts, without training.

Usage:
    python symbol_spotting/spot.py --image sheet.jpg (--coco ann.json | --prompts p.json) [options]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

if __package__ in (None, ""):  # run as a script: make the package importable
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from symbol_spotting.metrics import evaluate  # noqa: E402
from symbol_spotting.prompts import (  # noqa: E402
    SheetPrompts,
    default_legend_region,
    load_coco,
    load_json,
)
from symbol_spotting.tiling import (  # noqa: E402
    centers_in_region,
    drop_edge_boxes,
    make_tiles,
    nms_per_class,
)

DEFAULT_MODEL = "yoloe-26n-seg.pt"

# fixed BGR palette, one colour per local class
PALETTE = [
    (0, 0, 230), (0, 150, 0), (230, 0, 0), (0, 140, 255), (200, 0, 200), (170, 170, 0),
    (0, 200, 200), (120, 60, 0), (60, 0, 120), (90, 90, 90), (0, 90, 160), (160, 0, 90),
]  # fmt: skip


def add_detection_args(p: argparse.ArgumentParser) -> None:
    """Options shared by spot.py and spot_pdf.py."""
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--coco", help="CVAT COCO 1.0 export with legend_item / object")
    src.add_argument("--prompts", help="hand-written JSON with legend_items")
    p.add_argument(
        "--model", default=DEFAULT_MODEL, help=f"YOLOE weights (default {DEFAULT_MODEL})"
    )
    p.add_argument("--tile", type=int, default=640, help="tile size in px, also imgsz")
    p.add_argument("--overlap", type=float, default=0.25, help="tile overlap fraction")
    p.add_argument("--conf", type=float, default=0.05, help="confidence threshold (low: recall)")
    p.add_argument("--iou", type=float, default=0.5, help="IoU for NMS")
    p.add_argument(
        "--agnostic", action="store_true", help="class-agnostic NMS: one class per symbol"
    )
    p.add_argument("--device", default=None, help="mps | cpu | cuda (default: mps if available)")
    p.add_argument("--legend-region", default=None, help="x1,y1,x2,y2 to exclude from results")
    p.add_argument("--legend-margin", type=int, default=40, help="margin around legend refs, px")
    p.add_argument("--out", default="outputs/symbol_spotting", help="output folder")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--image", required=True, help="drawing sheet (jpg/png)")
    add_detection_args(p)
    return p.parse_args(argv)


def pick_device(requested: str | None) -> str:
    import torch

    if requested:
        if requested == "mps" and not torch.backends.mps.is_available():
            print("mps is not available, falling back to cpu", file=sys.stderr)
            return "cpu"
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_sheet_prompts(args: argparse.Namespace, image_name: str) -> SheetPrompts:
    if args.coco:
        return load_coco(args.coco, Path(image_name).name)
    return load_json(args.prompts)


def resolve_legend_region(args, sheet: SheetPrompts, width: int, height: int):
    if args.legend_region:
        vals = [int(v) for v in args.legend_region.split(",")]
        if len(vals) != 4:
            raise ValueError("--legend-region must be x1,y1,x2,y2")
        return tuple(vals)
    if sheet.legend_region is not None:
        return sheet.legend_region
    return default_legend_region(sheet.items, args.legend_margin, width, height)


def reference_window(bbox, tile: int, width: int, height: int):
    """Tile-sized window around a reference box, so the symbol keeps its native scale."""
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    wx1 = int(np.clip(cx - tile // 2, 0, max(0, width - tile)))
    wy1 = int(np.clip(cy - tile // 2, 0, max(0, height - tile)))
    return wx1, wy1, min(width, wx1 + tile), min(height, wy1 + tile)


def build_vpe(model, img: np.ndarray, sheet: SheetPrompts, tile: int, device: str):
    """One visual prompt embedding per legend item, computed on a native-scale crop around it,
    then concatenated in class order: shape (1, N, D)."""
    import torch

    h, w = img.shape[:2]
    pes = []
    for it in sheet.items:
        wx1, wy1, wx2, wy2 = reference_window(it.bbox, tile, w, h)
        crop = np.ascontiguousarray(img[wy1:wy2, wx1:wx2])
        x1, y1, x2, y2 = it.bbox
        prompt = {
            "bboxes": np.array([[x1 - wx1, y1 - wy1, x2 - wx1, y2 - wy1]], dtype=np.float32),
            "cls": np.array([0]),
        }
        # refer_image makes YOLOE compute the VPE and store it via set_classes (model.model.pe)
        model.predict(
            crop, visual_prompts=prompt, refer_image=crop, imgsz=tile, device=device, verbose=False
        )
        pes.append(model.model.pe.detach().clone())
    return torch.cat(pes, dim=1)


def detect(model, img, sheet, region, args, device):
    """Tiled inference with the classes already set. Returns (boxes, scores, cls) in sheet px."""
    h, w = img.shape[:2]
    tiles = make_tiles(w, h, args.tile, args.overlap)
    all_boxes, all_scores, all_cls = [], [], []
    for tx1, ty1, tx2, ty2 in tiles:
        crop = np.ascontiguousarray(img[ty1:ty2, tx1:tx2])
        res = model.predict(
            crop,
            conf=args.conf,
            iou=args.iou,
            imgsz=args.tile,
            device=device,
            agnostic_nms=args.agnostic,
            verbose=False,
        )[0]
        if res.boxes is None or not len(res.boxes):
            continue
        boxes = res.boxes.xyxy.cpu().numpy() + np.array([tx1, ty1, tx1, ty1], dtype=np.float32)
        keep = drop_edge_boxes(boxes, (tx1, ty1, tx2, ty2), w, h) if args.overlap > 0 else None
        if keep is None:
            keep = np.ones(len(boxes), dtype=bool)
        all_boxes.append(boxes[keep])
        all_scores.append(res.boxes.conf.cpu().numpy()[keep])
        all_cls.append(res.boxes.cls.cpu().numpy().astype(int)[keep])
    if not all_boxes:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int), len(tiles)
    boxes, scores, cls = (
        np.concatenate(all_boxes),
        np.concatenate(all_scores),
        np.concatenate(all_cls),
    )
    outside = ~centers_in_region(boxes, region)
    boxes, scores, cls = boxes[outside], scores[outside], cls[outside]
    nms_cls = np.zeros_like(cls) if args.agnostic else cls
    keep = nms_per_class(boxes, scores, nms_cls, args.iou)
    return boxes[keep], scores[keep], cls[keep], len(tiles)


def _ascii(text: str) -> str:
    return text if text.isascii() else ""


def draw(img: np.ndarray, sheet: SheetPrompts, region, detections: list[dict]) -> np.ndarray:
    out = img.copy()
    by_id = {it.legend_id: it for it in sheet.items}
    x1, y1, x2, y2 = region
    cv2.rectangle(out, (x1, y1), (x2, y2), (160, 160, 160), 1)
    for it in sheet.items:  # references: thin dashed boxes
        color = PALETTE[it.cls % len(PALETTE)]
        _dashed_rect(out, it.bbox, color)
        cv2.putText(out, it.legend_id, (it.bbox[2] + 4, it.bbox[3]), 0, 0.5, color, 1, cv2.LINE_AA)
    for d in detections:
        it = by_id[d["legend_id"]]
        color = PALETTE[it.cls % len(PALETTE)]
        bx1, by1, bx2, by2 = (int(round(v)) for v in d["bbox"])
        cv2.rectangle(out, (bx1, by1), (bx2, by2), color, 2)
        name = _ascii(it.meaning)
        label = (
            f"{it.legend_id}:{name} {d['score']:.2f}"
            if name
            else f"{it.legend_id} {d['score']:.2f}"
        )
        cv2.putText(out, label, (bx1, max(12, by1 - 4)), 0, 0.45, color, 1, cv2.LINE_AA)
    return out


def _dashed_rect(img, bbox, color, dash: int = 4):
    x1, y1, x2, y2 = bbox
    for x in range(x1, x2, dash * 2):
        cv2.line(img, (x, y1), (min(x + dash, x2), y1), color, 1)
        cv2.line(img, (x, y2), (min(x + dash, x2), y2), color, 1)
    for y in range(y1, y2, dash * 2):
        cv2.line(img, (x1, y), (x1, min(y + dash, y2)), color, 1)
        cv2.line(img, (x2, y), (x2, min(y + dash, y2)), color, 1)


def print_metrics(m: dict, sheet: SheetPrompts) -> None:
    print(f"\nIoU >= {m['iou_thr']}")
    print(
        f"{'legend_id':>9} {'tp':>4} {'fp':>4} {'fn':>4} {'prec':>6} {'rec':>6} {'f1':>6}  meaning"
    )
    by_id = {it.legend_id: it for it in sheet.items}
    for lid, c in m["per_class"].items():
        print(
            f"{lid:>9} {c['tp']:>4} {c['fp']:>4} {c['fn']:>4} {c['precision']:6.3f} "
            f"{c['recall']:6.3f} {c['f1']:6.3f}  {by_id[lid].meaning}"
        )
    mm = m["macro"]
    print(f"{'macro':>9} {'':>14} {mm['precision']:6.3f} {mm['recall']:6.3f} {mm['f1']:6.3f}")


def spot_sheet(img: np.ndarray, sheet: SheetPrompts, region, args) -> tuple[list[dict], dict]:
    """Full YOLOE pass on one sheet: VPE from the legend, then tiled detection.

    Returns detections sorted by score and run info (device, tiles)."""
    device = pick_device(args.device)
    from ultralytics import YOLOE

    model = YOLOE(args.model)
    vpe = build_vpe(model, img, sheet, args.tile, device)
    model.set_classes([it.legend_id for it in sheet.items], vpe)
    model.predictor = None  # fresh predictor for the new classes

    boxes, scores, cls, n_tiles = detect(model, img, sheet, region, args, device)
    items = sheet.by_cls()
    detections = [
        {
            "legend_id": items[int(c)].legend_id,
            "meaning": items[int(c)].meaning,
            "bbox": [round(float(v), 1) for v in b],
            "score": round(float(s), 4),
        }
        for b, s, c in sorted(zip(boxes, scores, cls, strict=True), key=lambda x: -x[1])
    ]
    return detections, {"device": device, "tiles": n_tiles}


def write_results(
    out_dir: Path, stem: str, source: str, img, sheet, region, detections, args, info, extra=None
) -> dict:
    """Write <stem>_pred.png, <stem>_pred.json and, with GT objects, <stem>_metrics.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / f"{stem}_pred.png"), draw(img, sheet, region, detections))
    params = {k: v for k, v in vars(args).items() if k not in ("image", "pdf", "model")}
    params.update(info, legend_region=list(region))
    result = {
        "image": source,
        "model": args.model,
        "params": params,
        "legend": [
            {"legend_id": it.legend_id, "cls": it.cls, "meaning": it.meaning, "bbox": list(it.bbox)}
            for it in sheet.items
        ],
        "detections": detections,
        **(extra or {}),
    }
    (out_dir / f"{stem}_pred.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"{len(detections)} detections on {info['tiles']} tiles, device {info['device']}")

    if sheet.objects:
        metrics = evaluate(
            [(d["legend_id"], d["bbox"], d["score"]) for d in detections],
            [(o.legend_id, o.bbox) for o in sheet.objects],
            [it.legend_id for it in sheet.items],
            iou_thr=0.5,
        )
        (out_dir / f"{stem}_metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print_metrics(metrics, sheet)
    return result


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    img = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"cannot read image {args.image}")
    h, w = img.shape[:2]
    sheet = load_sheet_prompts(args, args.image)
    region = resolve_legend_region(args, sheet, w, h)
    detections, info = spot_sheet(img, sheet, region, args)
    out_dir = Path(args.out)
    write_results(
        out_dir, Path(args.image).stem, args.image, img, sheet, region, detections, args, info
    )
    print(f"results -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
