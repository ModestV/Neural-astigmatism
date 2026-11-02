"""Synthetic drawing sheet for an end-to-end check: a legend with 4 symbols and 30-50 copies of
them scattered over a plan with wall and noise lines. Writes <out>/<name>.png and a CVAT-like
COCO 1.0 JSON with ``legend_item`` and ``object`` annotations.

Usage:
    python symbol_spotting/make_synthetic.py --out outputs/symbol_spotting/synthetic --seed 0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

W, H = 3000, 2000
BLACK = (0, 0, 0)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _fan(img, x, y, s):
    c = (x + s // 2, y + s // 2)
    cv2.circle(img, c, s // 2 - 1, BLACK, 2, cv2.LINE_AA)
    cv2.putText(img, "F", (c[0] - 7, c[1] + 8), FONT, 0.7, BLACK, 2, cv2.LINE_AA)


def _smoke(img, x, y, s):
    cv2.rectangle(img, (x + 1, y + 1), (x + s - 2, y + s - 2), BLACK, 2)
    cv2.putText(img, "SD/CO", (x + 3, y + s // 2 + 4), FONT, 0.36, BLACK, 1, cv2.LINE_AA)


def _duplex(img, x, y, s):
    c = (x + s // 2, y + s // 2)
    cv2.circle(img, c, s // 2 - 1, BLACK, 2, cv2.LINE_AA)
    for dx in (-s // 6, s // 6):
        cv2.line(img, (c[0] + dx, y + 4), (c[0] + dx, y + s - 5), BLACK, 2)


def _gfci(img, x, y, s):
    _duplex(img, x, y, s)  # same outlet, distinguished only by a small label
    cv2.putText(img, "GFCI", (x + s + 2, y + s // 2 + 4), FONT, 0.35, BLACK, 1, cv2.LINE_AA)


# legend_id, meaning, draw function, symbol size, label width added to the box (GFCI text)
SYMBOLS = [
    ("1", "exhaust fan", _fan, 36, 0),
    ("2", "smoke detector", _smoke, 44, 0),
    ("3", "duplex receptacle", _duplex, 32, 0),
    ("4", "gfci receptacle", _gfci, 32, 32),
]
LEGEND_X, LEGEND_Y, LEGEND_ROW = 2500, 120, 80


def _draw_plan_lines(img, rng):
    for _ in range(14):  # walls
        x1, y1 = rng.integers(40, 2350), rng.integers(40, 1950)
        if rng.random() < 0.5:
            cv2.line(img, (x1, y1), (min(2380, x1 + rng.integers(200, 900)), y1), BLACK, 4)
        else:
            cv2.line(img, (x1, y1), (x1, min(1960, y1 + rng.integers(200, 900))), BLACK, 4)
    for _ in range(120):  # thin noise: dimensions, hatching
        x1, y1 = rng.integers(0, 2400), rng.integers(0, H)
        x2, y2 = min(2400, x1 + rng.integers(-150, 150)), y1 + rng.integers(-150, 150)
        cv2.line(img, (x1, y1), (x2, y2), (90, 90, 90), 1, cv2.LINE_AA)
    for _ in range(25):  # stray text
        x, y = rng.integers(20, 2350), rng.integers(30, 1980)
        cv2.putText(img, f"R{rng.integers(100, 999)}", (x, y), FONT, 0.5, (60, 60, 60), 1)


def _overlaps(box, boxes, pad=12):
    x1, y1, x2, y2 = box
    return any(
        x1 < b[2] + pad and b[0] < x2 + pad and y1 < b[3] + pad and b[1] < y2 + pad for b in boxes
    )


def make_sheet(seed: int):
    rng = np.random.default_rng(seed)
    img = np.full((H, W, 3), 255, np.uint8)
    _draw_plan_lines(img, rng)
    cv2.rectangle(img, (2440, 40), (2980, LEGEND_Y + LEGEND_ROW * len(SYMBOLS) + 20), BLACK, 2)
    cv2.putText(img, "LEGEND", (2460, 85), FONT, 0.8, BLACK, 2, cv2.LINE_AA)

    legend, objects = [], []
    for row, (lid, meaning, fn, s, extra) in enumerate(SYMBOLS):
        x, y = LEGEND_X, LEGEND_Y + row * LEGEND_ROW
        cv2.rectangle(img, (x - 8, y - 8), (x + s + extra + 8, y + s + 8), (255, 255, 255), -1)
        fn(img, x, y, s)
        cv2.putText(img, meaning.upper(), (2640, y + s // 2 + 6), FONT, 0.55, BLACK, 1, cv2.LINE_AA)
        legend.append((lid, meaning, (x, y, x + s + extra, y + s)))

    n = int(rng.integers(30, 51))
    placed: list[tuple[int, int, int, int]] = []
    while len(objects) < n:
        lid, _, fn, s, extra = SYMBOLS[int(rng.integers(len(SYMBOLS)))]
        x, y = int(rng.integers(20, 2380 - s - extra)), int(rng.integers(20, H - s - 20))
        box = (x, y, x + s + extra, y + s)
        if _overlaps(box, placed):
            continue
        cv2.rectangle(img, (x - 3, y - 3), (box[2] + 3, box[3] + 3), (255, 255, 255), -1)
        fn(img, x, y, s)
        placed.append(box)
        objects.append((lid, box))
    return img, legend, objects


def to_coco(file_name: str, legend, objects) -> dict:
    anns = []

    def add(cat, lid, box, meaning=""):
        x1, y1, x2, y2 = box
        anns.append(
            {
                "id": len(anns) + 1,
                "image_id": 1,
                "category_id": cat,
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "area": (x2 - x1) * (y2 - y1),
                "iscrowd": 0,
                "attributes": {"legend_id": lid, "meaning": meaning, "occluded": False},
            }
        )

    for lid, meaning, box in legend:
        add(1, lid, box, meaning)
    for lid, box in objects:
        add(2, lid, box)
    return {
        "info": {"description": "synthetic sheet"},
        "images": [{"id": 1, "file_name": file_name, "width": W, "height": H}],
        "categories": [
            {"id": 1, "name": "legend_item", "supercategory": ""},
            {"id": 2, "name": "object", "supercategory": ""},
        ],
        "annotations": anns,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="outputs/symbol_spotting/synthetic")
    p.add_argument("--name", default="synthetic_sheet")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    img, legend, objects = make_sheet(args.seed)
    file_name = f"{args.name}.png"
    cv2.imwrite(str(out / file_name), img)
    coco = to_coco(file_name, legend, objects)
    (out / f"{args.name}_coco.json").write_text(json.dumps(coco, indent=2), encoding="utf-8")
    print(f"{len(objects)} objects, {len(legend)} legend items -> {out}")


if __name__ == "__main__":
    main()
