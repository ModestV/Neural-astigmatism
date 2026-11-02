"""Find legend symbols on a vector PDF page and recolour their primitives instead of boxing them.

The page is rendered at --dpi, symbols are found with the same YOLOE pipeline as spot.py, then
the detection boxes are mapped back to PDF coordinates and the vector items inside them are
repainted in the class colour.

Usage:
    python symbol_spotting/spot_pdf.py --pdf plan.pdf --render-only          # PNG for CVAT
    python symbol_spotting/spot_pdf.py --pdf plan.pdf --coco ann.json [--page 1] [--dpi 300]

Reference boxes are pixel coordinates on the page rendered at --prompts-dpi (default: --dpi),
for example the PNG written by --render-only and annotated in CVAT.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

if __package__ in (None, ""):  # run as a script: make the package importable
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from symbol_spotting.prompts import GtObject, SheetPrompts, load_coco, load_json  # noqa: E402
from symbol_spotting.spot import (  # noqa: E402
    PALETTE,
    add_detection_args,
    resolve_legend_region,
    spot_sheet,
    write_results,
)
from symbol_spotting.tiling import nms_per_class  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--pdf", required=True, help="vector PDF with the drawing")
    p.add_argument("--page", type=int, default=1, help="page number, 1-based")
    p.add_argument("--dpi", type=float, default=300, help="render resolution for detection")
    p.add_argument("--prompts-dpi", type=float, default=None, help="DPI of reference boxes")
    p.add_argument("--coco-image", default=None, help="file_name in COCO (default: rendered PNG)")
    p.add_argument("--render-only", action="store_true", help="only write the PNG for annotation")
    p.add_argument("--paint-pad", type=float, default=0.1, help="box growth, share of its side")
    p.add_argument("--no-text", action="store_true", help="do not recolour text in boxes")
    p.add_argument("--no-legend", action="store_true", help="do not recolour legend references")
    if "--render-only" in (argv if argv is not None else sys.argv):
        p.set_defaults(coco=None, prompts=None)
        p.add_argument("--out", default="outputs/symbol_spotting")
        return p.parse_args(argv)
    add_detection_args(p)
    return p.parse_args(argv)


def scale_sheet(sheet: SheetPrompts, k: float) -> SheetPrompts:
    """Scale every box of the sheet by k (reference DPI to render DPI)."""
    if k == 1:
        return sheet

    def s(b):
        return tuple(int(round(v * k)) for v in b)

    return replace(
        sheet,
        items=[replace(it, bbox=s(it.bbox)) for it in sheet.items],
        objects=[GtObject(o.legend_id, s(o.bbox)) for o in sheet.objects],
        legend_region=s(sheet.legend_region) if sheet.legend_region else None,
    )


def rgb(cls: int) -> tuple[float, float, float]:
    b, g, r = PALETTE[cls % len(PALETTE)]
    return r / 255, g / 255, b / 255


def padded(box, pad: float):
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * pad, (y2 - y1) * pad
    return x1 - dx, y1 - dy, x2 + dx, y2 + dy


def one_per_symbol(detections: list[dict], iou: float = 0.5) -> list[dict]:
    """Detections to paint: among boxes of different classes overlapping with IoU >= iou only
    the best scoring one is kept, so every symbol gets a single colour."""
    if not detections:
        return []
    boxes = np.array([d["bbox"] for d in detections], dtype=float)
    scores = np.array([d["score"] for d in detections], dtype=float)
    keep = nms_per_class(boxes, scores, np.zeros(len(detections), dtype=int), iou)
    return [detections[i] for i in keep]


def main(argv: list[str] | None = None) -> int:
    import pymupdf

    from symbol_spotting.vector_paint import paint_page, pixel_box_to_page, render

    args = parse_args(argv)
    doc = pymupdf.open(args.pdf)
    if not 1 <= args.page <= len(doc):
        raise SystemExit(f"{args.pdf} has {len(doc)} pages, got --page {args.page}")
    page = doc[args.page - 1]
    if not page.get_drawings():
        print("warning: the page has no vector drawings (a scan?), nothing will be recoloured")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{Path(args.pdf).stem}_p{args.page}"
    img = render(page, args.dpi)
    png = out_dir / f"{stem}.png"
    cv2.imwrite(str(png), img)
    print(f"rendered {img.shape[1]}x{img.shape[0]} at {args.dpi:g} dpi -> {png}")
    if args.render_only:
        return 0

    if args.coco:
        sheet = load_coco(args.coco, args.coco_image or png.name)
    else:
        sheet = load_json(args.prompts)
    sheet = scale_sheet(sheet, args.dpi / (args.prompts_dpi or args.dpi))
    h, w = img.shape[:2]
    region = resolve_legend_region(args, sheet, w, h)
    detections, info = spot_sheet(img, sheet, region, args)

    by_id = {it.legend_id: it for it in sheet.items}
    for d in detections:
        d["painted"] = {"paths": 0, "items": 0, "chars": 0}
    targets = []  # (detection or None, legend item) in paint order: low score first
    for d in sorted(one_per_symbol(detections), key=lambda d: d["score"]):
        targets.append((d, by_id[d["legend_id"]]))
    if not args.no_legend:
        targets += [(None, it) for it in sheet.items]
    rects = [
        (
            pixel_box_to_page(padded(d["bbox"] if d else it.bbox, args.paint_pad), page, args.dpi),
            rgb(it.cls),
        )
        for d, it in targets
    ]
    reports = paint_page(page, rects, text=not args.no_text)
    for (d, _), rect_color, rep in zip(targets, rects, reports, strict=True):
        if d is not None:
            d["pdf_bbox"] = [round(v, 2) for v in rect_color[0]]
            d["painted"] = {"paths": rep.paths, "items": rep.items, "chars": rep.chars}

    painted_pdf = out_dir / f"{stem}_painted.pdf"
    doc.save(painted_pdf, garbage=3, deflate=True)
    cv2.imwrite(str(out_dir / f"{stem}_painted.png"), render(page, args.dpi))
    painted = [d for d, _ in targets if d is not None]
    hit = sum(1 for d in painted if d["painted"]["items"] or d["painted"]["chars"])
    extra = {"pdf": args.pdf, "page": args.page, "dpi": args.dpi, "painted_pdf": str(painted_pdf)}
    write_results(out_dir, stem, str(png), img, sheet, region, detections, args, info, extra)
    print(
        f"{len(painted)} symbols to paint ({len(detections) - len(painted)} overlapping "
        f"detections of other classes skipped), {hit} recoloured primitives -> {painted_pdf}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
