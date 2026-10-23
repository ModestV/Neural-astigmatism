"""Шаг 2 плана: рамки CVAT (пиксели растра листа) ↔ единицы страницы PDF/SVG.

Три системы координат одного листа:

* **пиксели** — растр, на котором размечали в CVAT (200 dpi, размер округлён вверх до целого);
* **видимая страница**, pt — то же, что видит пользователь и `extract.py`: начало слева сверху,
  ось Y вниз, `/Rotate` применён. Пиксели → pt: умножить на 72 / dpi;
* **неповёрнутая страница**, pt — система `page.get_drawings()` и `get_text()`. Переход —
  `page.derotation_matrix` (обратно — `page.rotation_matrix`).

dpi определяем по размерам картинки и страницы, а не по отношению сторон: так масштаб точный
(ровно 200/72), хотя размер картинки округлён до целого пикселя.

CVAT пишет повёрнутую рамку как неповёрнутую `bbox` плюс угол `rotation` вокруг её центра.
Для поиска примитивов берём описанную осевую рамку (идея — `experiments/symbol_research/common.py`
в ветке `research/yolo-symbol-spotting`).

Запуск — перевести рамки всех размеченных листов и проверить, что они лежат на странице:
    python coords.py <папки с PDF/SVG ...> [--json рамки.json]
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parent))  # соседние модули и при `python -I`

Box = tuple[float, float, float, float]  # x, y, w, h
Matrix6 = tuple[float, float, float, float, float, float]

ANNOTATIONS = Path(__file__).resolve().parents[3] / "datasets" / "labeled-dataset" / "annotations"
KNOWN_CATEGORIES = ("legend_item", "object")


def _apply(m: Matrix6, x: float, y: float) -> tuple[float, float]:
    a, b, c, d, e, f = m
    return a * x + c * y + e, b * x + d * y + f


def _transform_box(m: Matrix6, box: Box) -> Box:
    x, y, w, h = box
    pts = [_apply(m, px, py) for px, py in ((x, y), (x + w, y), (x + w, y + h), (x, y + h))]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)


@dataclass(frozen=True)
class PageFrame:
    """Связь пикселей растра CVAT, видимой и неповёрнутой страницы для одного листа."""

    width: float  # видимая страница, pt
    height: float
    image_w: int  # растр CVAT, px
    image_h: int
    dpi: int
    rotation: int
    rot: Matrix6  # неповёрнутая → видимая
    derot: Matrix6  # видимая → неповёрнутая

    @property
    def scale(self) -> float:
        """Пикселей растра в одном pt."""
        return self.dpi / 72

    @classmethod
    def from_page(cls, page: pymupdf.Page, image_w: int, image_h: int,
                  dpi: int | None = None) -> PageFrame:
        """Кадр по странице и размеру картинки. dpi подбирается, если не задан."""
        width, height = page.rect.width, page.rect.height
        if dpi is None:
            dpi = round(image_w * 72 / width)
        for size, image in ((width, image_w), (height, image_h)):
            if abs(size * dpi / 72 - image) > 1.0:
                raise ValueError(f"картинка {image_w}×{image_h} px не совпадает со страницей "
                                 f"{width:.2f}×{height:.2f} pt при {dpi} dpi")
        r, d = page.rotation_matrix, page.derotation_matrix
        return cls(width, height, int(image_w), int(image_h), int(dpi), page.rotation,
                   (r.a, r.b, r.c, r.d, r.e, r.f), (d.a, d.b, d.c, d.d, d.e, d.f))

    def px_to_pt(self, box: Box) -> Box:
        """Пиксели растра → видимая страница, pt."""
        k = self.scale
        return box[0] / k, box[1] / k, box[2] / k, box[3] / k

    def pt_to_px(self, box: Box) -> Box:
        """Видимая страница, pt → пиксели растра."""
        k = self.scale
        return box[0] * k, box[1] * k, box[2] * k, box[3] * k

    def visible_to_raw(self, box: Box) -> Box:
        """Видимая страница → неповёрнутая (система `get_drawings`)."""
        return _transform_box(self.derot, box)

    def raw_to_visible(self, box: Box) -> Box:
        return _transform_box(self.rot, box)


def rotated_aabb(box: Box, rotation: float) -> Box:
    """Описанная осевая рамка рамки `box`, повёрнутой на `rotation` градусов вокруг центра."""
    if rotation % 360 == 0:
        return box
    x, y, w, h = box
    t = math.radians(rotation)
    c, s = abs(math.cos(t)), abs(math.sin(t))
    nw, nh = w * c + h * s, w * s + h * c
    cx, cy = x + w / 2, y + h / 2
    return cx - nw / 2, cy - nh / 2, nw, nh


def sheet_key(file_name: str) -> str:
    """Имя листа по имени картинки в COCO: `04_lakeview[1]000000000.jpeg-1.jpg` → `04_lakeview`."""
    name = file_name.replace("\\", "/").rsplit("/", 1)[-1]
    if "000000000" in name:  # картинки PDF-листов из CVAT: <имя>000000000.jpeg-1.jpg
        name = name.split("000000000")[0]
    else:
        name = Path(name).stem
    return re.sub(r"\[\d+\]$", "", name)


@dataclass(frozen=True)
class Annotation:
    """Одна рамка COCO как есть: пиксели растра и атрибуты CVAT."""

    coco_id: int
    category: str  # legend_item | object
    bbox_px: Box
    legend_id: str | None
    rotation: float
    attributes: dict = field(hash=False, compare=False)


@dataclass
class SheetAnnotations:
    sheet: str
    file_name: str
    image_w: int
    image_h: int
    source: str  # файл разметки
    annotations: list[Annotation]


def _legend_id(value) -> str | None:
    if value is None:
        return None
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    text = str(value).strip()
    return text or None


def load_coco_boxes(paths: list[Path]) -> dict[str, SheetAnnotations]:
    """Рамки COCO по листам. Классы сопоставляются по имени; пустые листы пропускаются."""
    sheets: dict[str, SheetAnnotations] = {}
    for path in map(Path, paths):
        data = json.loads(path.read_text(encoding="utf-8"))
        names = {c["id"]: c["name"] for c in data["categories"]}
        by_image = {}
        for image in data["images"]:
            key = sheet_key(image["file_name"])
            by_image[image["id"]] = SheetAnnotations(key, image["file_name"], int(image["width"]),
                                                     int(image["height"]), path.name, [])
        for ann in data["annotations"]:
            category = names.get(ann["category_id"])
            if category not in KNOWN_CATEGORIES:
                continue
            attrs = dict(ann.get("attributes") or {})
            by_image[ann["image_id"]].annotations.append(Annotation(
                int(ann["id"]), category, tuple(float(v) for v in ann["bbox"]),
                _legend_id(attrs.get("legend_id")), float(attrs.get("rotation") or 0.0), attrs))
        for sheet in by_image.values():
            if not sheet.annotations:
                continue
            if sheet.sheet in sheets:
                first = sheets[sheet.sheet].source
                raise ValueError(f"лист {sheet.sheet} размечен дважды: {first}, "
                                 f"{sheet.source}")
            sheets[sheet.sheet] = sheet
    return sheets


@dataclass(frozen=True)
class PageBox:
    """Рамка на видимой странице, pt. Для повёрнутой в CVAT рамки — описанная осевая."""

    coco_id: int
    category: str
    legend_id: str | None
    bbox: Box
    rotation: float
    bbox_px: Box


def page_boxes(frame: PageFrame, sheet: SheetAnnotations) -> list[PageBox]:
    """Все рамки листа в единицах видимой страницы, в порядке файла разметки."""
    if (sheet.image_w, sheet.image_h) != (frame.image_w, frame.image_h):
        raise ValueError(f"{sheet.sheet}: картинка в разметке {sheet.image_w}×{sheet.image_h}, "
                         f"а кадр построен для {frame.image_w}×{frame.image_h}")
    return [PageBox(a.coco_id, a.category, a.legend_id,
                    frame.px_to_pt(rotated_aabb(a.bbox_px, a.rotation)), a.rotation, a.bbox_px)
            for a in sheet.annotations]


def frame_for(source: Path, sheet: SheetAnnotations) -> PageFrame:
    """Кадр для файла PDF/SVG и размеченной картинки этого листа."""
    from extract import open_document

    doc = open_document(Path(source))
    try:
        return PageFrame.from_page(doc[0], sheet.image_w, sheet.image_h)
    finally:
        doc.close()


def find_source(sheet: str, roots: list[Path]) -> Path | None:
    """Файл листа `<sheet>.pdf` или `<sheet>.svg` в папках `roots` (рекурсивно)."""
    for root in roots:
        for suffix in (".pdf", ".svg"):
            found = sorted(Path(root).rglob(f"{sheet}{suffix}"))
            if found:
                return found[0]
    return None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("roots", nargs="+", type=Path, help="папки с исходными PDF/SVG")
    parser.add_argument("--annotations", type=Path, default=ANNOTATIONS)
    parser.add_argument("--json", type=Path, help="куда записать рамки в pt")
    args = parser.parse_args(argv)
    sheets = load_coco_boxes(sorted(args.annotations.glob("*.json")))
    out = {}
    for key, sheet in sorted(sheets.items()):
        source = find_source(key, args.roots)
        if source is None:
            print(f"{key}: нет файла чертежа")
            continue
        frame = frame_for(source, sheet)
        boxes = page_boxes(frame, sheet)
        outside = [b.coco_id for b in boxes
                   if b.bbox[0] < -1 or b.bbox[1] < -1 or b.bbox[0] + b.bbox[2] > frame.width + 1
                   or b.bbox[1] + b.bbox[3] > frame.height + 1]
        print(f"{key:42s} {frame.dpi} dpi rot {frame.rotation:3d}  рамок {len(boxes):4d}  "
              f"за краем страницы: {len(outside)}")
        out[key] = {"source": source.name, "dpi": frame.dpi, "rotation": frame.rotation,
                    "page_pt": [frame.width, frame.height],
                    "boxes": [{"coco_id": b.coco_id, "category": b.category,
                               "legend_id": b.legend_id, "rotation": b.rotation,
                               "bbox": dict(zip("xywh", (round(v, 3) for v in b.bbox)))}
                              for b in boxes]}
    if args.json:
        args.json.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
