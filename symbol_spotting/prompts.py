"""Loading of legend references (visual prompts) and ground-truth objects.

Sources: CVAT "COCO 1.0" export (labels ``legend_item`` and ``object`` with text attributes
``legend_id`` and ``meaning``) or a hand-written JSON file, see README.md.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

Box = tuple[int, int, int, int]

LEGEND_LABEL = "legend_item"
OBJECT_LABEL = "object"


@dataclass
class LegendItem:
    legend_id: str
    bbox: Box  # xyxy in sheet pixels
    meaning: str = ""
    cls: int = -1  # local class index 0..N-1 on this sheet


@dataclass
class GtObject:
    legend_id: str
    bbox: Box


@dataclass
class SheetPrompts:
    image: str
    items: list[LegendItem]
    objects: list[GtObject] = field(default_factory=list)
    legend_region: Box | None = None

    def by_cls(self) -> dict[int, LegendItem]:
        return {it.cls: it for it in self.items}


def _legend_id(raw, where: str) -> str:
    lid = "" if raw is None else str(raw).strip()
    if not lid:
        raise ValueError(f"{where}: missing legend_id")
    return lid


def _sort_key(lid: str):
    return (0, int(lid), lid) if lid.lstrip("-").isdigit() else (1, 0, lid)


def _xyxy(bbox, where: str) -> Box:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise ValueError(f"{where}: bbox must be [x1, y1, x2, y2], got {bbox!r}")
    x1, y1, x2, y2 = (int(round(float(v))) for v in bbox)
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"{where}: bbox must have x2 > x1 and y2 > y1, got {bbox!r}")
    return x1, y1, x2, y2


def _finalize(sheet: SheetPrompts) -> SheetPrompts:
    """Validate legend ids and assign local class indices sorted by legend_id."""
    if not sheet.items:
        raise ValueError(f"{sheet.image or 'prompts'}: no legend_item references")
    seen: set[str] = set()
    for it in sheet.items:
        if it.legend_id in seen:
            raise ValueError(f"duplicate legend_item with legend_id '{it.legend_id}'")
        seen.add(it.legend_id)
    sheet.items.sort(key=lambda it: _sort_key(it.legend_id))
    for i, it in enumerate(sheet.items):
        it.cls = i
    for obj in sheet.objects:
        if obj.legend_id not in seen:
            raise ValueError(
                f"object with legend_id '{obj.legend_id}' has no legend_item reference"
            )
    return sheet


def load_coco(path: str | Path, image_name: str) -> SheetPrompts:
    """Read references and objects of one image from a CVAT COCO 1.0 export.

    The image is matched by file name (directories in ``file_name`` are ignored)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    target = Path(image_name).name
    images = [im for im in data.get("images", []) if Path(im["file_name"]).name == target]
    if not images:
        raise ValueError(f"{path}: image '{target}' not found in 'images'")
    image_id = images[0]["id"]
    cats = {c["id"]: c["name"] for c in data.get("categories", [])}

    items, objects = [], []
    for ann in data.get("annotations", []):
        if ann.get("image_id") != image_id:
            continue
        label = cats.get(ann.get("category_id"))
        if label not in (LEGEND_LABEL, OBJECT_LABEL):
            continue
        where = f"annotation {ann.get('id')} ({label})"
        attrs = ann.get("attributes") or {}
        x, y, w, h = ann["bbox"]
        bbox = _xyxy([x, y, x + w, y + h], where)
        lid = _legend_id(attrs.get("legend_id"), where)
        if label == LEGEND_LABEL:
            items.append(LegendItem(lid, bbox, str(attrs.get("meaning") or "").strip()))
        else:
            objects.append(GtObject(lid, bbox))
    return _finalize(SheetPrompts(images[0]["file_name"], items, objects))


def load_json(path: str | Path) -> SheetPrompts:
    """Read the hand-written format: {image, legend_region?, legend_items: [{legend_id, bbox,
    meaning?}]}, bbox in xyxy sheet pixels."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    items = []
    for i, raw in enumerate(data.get("legend_items", [])):
        where = f"{path}: legend_items[{i}]"
        items.append(
            LegendItem(
                _legend_id(raw.get("legend_id"), where),
                _xyxy(raw.get("bbox"), where),
                str(raw.get("meaning") or "").strip(),
            )
        )
    region = data.get("legend_region")
    region = _xyxy(region, f"{path}: legend_region") if region is not None else None
    return _finalize(SheetPrompts(str(data.get("image", "")), items, legend_region=region))


def default_legend_region(items: list[LegendItem], margin: int, width: int, height: int) -> Box:
    """Union of reference boxes expanded by margin and clipped to the sheet."""
    x1 = min(it.bbox[0] for it in items) - margin
    y1 = min(it.bbox[1] for it in items) - margin
    x2 = max(it.bbox[2] for it in items) + margin
    y2 = max(it.bbox[3] for it in items) + margin
    return max(0, x1), max(0, y1), min(width, x2), min(height, y2)
