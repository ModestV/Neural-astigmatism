"""Synthetic vector PDF drawing for an end-to-end check of spot_pdf.py.

A legend with 4 symbols and 30-50 copies on a plan with walls; some copies sit on a wall line,
so recolouring must keep the wall black. Writes <out>/<name>.pdf and a COCO 1.0 JSON with
``legend_item`` / ``object`` boxes in pixels of the page rendered at --dpi (file name
``<name>_p1.png``, as spot_pdf.py writes it).

Usage:
    python symbol_spotting/make_synthetic_pdf.py --out outputs/symbol_spotting/synthetic_pdf
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pymupdf

W, H = 1224, 792  # tabloid landscape, points
BLACK = (0, 0, 0)
GRAY = (0.45, 0.45, 0.45)
PLAN_X2 = 980  # plan area ends here, legend to the right


def _fan(page, x, y, s):
    page.draw_circle((x + s / 2, y + s / 2), s / 2 - 0.5, color=BLACK, width=1)
    page.insert_text((x + s / 2 - 3.2, y + s / 2 + 3.5), "F", fontsize=10, color=BLACK)


def _smoke(page, x, y, s):
    page.draw_rect(pymupdf.Rect(x + 0.5, y + 0.5, x + s - 0.5, y + s - 0.5), color=BLACK, width=1)
    page.insert_text((x + 1.5, y + s / 2 + 2), "SD/CO", fontsize=5, color=BLACK)


def _duplex(page, x, y, s):
    cx, cy = x + s / 2, y + s / 2
    page.draw_circle((cx, cy), s / 2 - 0.5, color=BLACK, width=1)
    for dx in (-s / 6, s / 6):
        page.draw_line((cx + dx, y + 2), (cx + dx, y + s - 2), color=BLACK, width=1)


def _gfci(page, x, y, s):
    _duplex(page, x, y, s)
    page.insert_text((x + s + 1, y + s / 2 + 2), "GFCI", fontsize=5, color=BLACK)


# legend_id, meaning, draw, size (pt), extra width for the label (GFCI)
SYMBOLS = [
    ("1", "exhaust fan", _fan, 16, 0),
    ("2", "smoke detector", _smoke, 18, 0),
    ("3", "duplex receptacle", _duplex, 14, 0),
    ("4", "gfci receptacle", _gfci, 14, 13),
]


def _overlaps(box, boxes, pad=10):
    x1, y1, x2, y2 = box
    return any(
        x1 < b[2] + pad and b[0] < x2 + pad and y1 < b[3] + pad and b[1] < y2 + pad for b in boxes
    )


def make_pdf(path: Path, seed: int):
    rng = np.random.default_rng(seed)
    doc = pymupdf.open()
    page = doc.new_page(width=W, height=H)

    walls = []
    for _ in range(12):
        x, y = float(rng.integers(30, PLAN_X2 - 300)), float(rng.integers(30, H - 30))
        if rng.random() < 0.5:
            walls.append(((x, y), (x + float(rng.integers(150, 300)), y)))
        else:
            walls.append(((x, y), (x, min(H - 20, y + float(rng.integers(150, 300))))))
    for a, b in walls:
        page.draw_line(a, b, color=BLACK, width=2.5)
    for _ in range(60):  # thin dimension-like lines
        x, y = float(rng.integers(0, PLAN_X2 - 60)), float(rng.integers(0, H))
        page.draw_line((x, y), (x + float(rng.integers(-60, 60)), y + float(rng.integers(-60, 60))),
                       color=GRAY, width=0.4)  # fmt: skip
    for _ in range(15):
        x, y = float(rng.integers(20, PLAN_X2 - 60)), float(rng.integers(20, H - 10))
        page.insert_text((x, y), f"R{rng.integers(100, 999)}", fontsize=7, color=GRAY)

    lx, ly, row = 1010, 80, 40
    page.draw_rect(pymupdf.Rect(995, 30, 1205, ly + row * len(SYMBOLS) + 10), color=BLACK, width=1)
    page.insert_text((1005, 52), "LEGEND", fontsize=11, color=BLACK)
    legend, objects, placed = [], [], []
    for i, (lid, meaning, fn, s, extra) in enumerate(SYMBOLS):
        y = ly + i * row
        fn(page, lx, y, s)
        page.insert_text((1060, y + s / 2 + 3), meaning.upper(), fontsize=7, color=BLACK)
        legend.append((lid, meaning, (lx, y, lx + s + extra, y + s)))

    n = int(rng.integers(30, 51))
    on_wall = 0
    while len(objects) < n:
        lid, _, fn, s, extra = SYMBOLS[int(rng.integers(len(SYMBOLS)))]
        if on_wall < n // 3 and lid in ("3", "4"):  # receptacles centred on a wall line
            (ax, ay), (bx, by) = walls[int(rng.integers(len(walls)))]
            t = float(rng.random())
            x, y = ax + (bx - ax) * t - s / 2, ay + (by - ay) * t - s / 2
        else:
            x, y = float(rng.integers(20, PLAN_X2 - 40)), float(rng.integers(20, H - 40))
        box = (x, y, x + s + extra, y + s)
        if box[0] < 5 or box[2] > PLAN_X2 or box[1] < 5 or box[3] > H - 5 or _overlaps(box, placed):
            continue
        if lid in ("3", "4") and on_wall < n // 3:
            on_wall += 1
        fn(page, x, y, s)
        placed.append(box)
        objects.append((lid, box))
    doc.save(path)
    return legend, objects, on_wall


def to_coco(file_name: str, legend, objects, dpi: float) -> dict:
    k = dpi / 72
    anns = []

    def add(cat, lid, box, meaning=""):
        x1, y1, x2, y2 = (v * k for v in box)
        anns.append(
            {
                "id": len(anns) + 1,
                "image_id": 1,
                "category_id": cat,
                "bbox": [round(x1, 1), round(y1, 1), round(x2 - x1, 1), round(y2 - y1, 1)],
                "area": round((x2 - x1) * (y2 - y1), 1),
                "iscrowd": 0,
                "attributes": {"legend_id": lid, "meaning": meaning, "occluded": False},
            }
        )

    for lid, meaning, box in legend:
        add(1, lid, box, meaning)
    for lid, box in objects:
        add(2, lid, box)
    return {
        "info": {"description": f"synthetic vector sheet, boxes at {dpi:g} dpi"},
        "images": [
            {"id": 1, "file_name": file_name, "width": round(W * k), "height": round(H * k)}
        ],
        "categories": [{"id": 1, "name": "legend_item"}, {"id": 2, "name": "object"}],
        "annotations": anns,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="outputs/symbol_spotting/synthetic_pdf")
    p.add_argument("--name", default="synthetic_plan")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dpi", type=float, default=150, help="DPI of the COCO boxes")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    legend, objects, on_wall = make_pdf(out / f"{args.name}.pdf", args.seed)
    coco = to_coco(f"{args.name}_p1.png", legend, objects, args.dpi)
    (out / f"{args.name}_coco.json").write_text(json.dumps(coco, indent=2), encoding="utf-8")
    print(f"{len(objects)} objects ({on_wall} on walls), {len(legend)} legend items -> {out}")


if __name__ == "__main__":
    main()
