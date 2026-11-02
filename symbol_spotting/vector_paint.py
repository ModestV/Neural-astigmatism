"""Recolour vector primitives of a PDF page that belong to detected symbols.

A detection box (in raster pixels) is mapped back to PDF coordinates. Every drawing item (line,
curve, rectangle, quad) whose points all lie inside the box is redrawn on top in the class
colour with the original width, dashes and fill; text characters inside the box are replaced
by the same characters in the class colour. Wall lines that only pass through the box have
endpoints outside it and are left untouched.

The original primitives stay underneath the overlay, so the page content is not rewritten.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import pymupdf

Rgb = tuple[float, float, float]


def pixel_matrix(page: pymupdf.Page, dpi: float) -> pymupdf.Matrix:
    """Matrix from (unrotated) page coordinates to pixels of ``page.get_pixmap(dpi=dpi)``."""
    zoom = dpi / 72
    return page.rotation_matrix * pymupdf.Matrix(zoom, zoom)


def render(page: pymupdf.Page, dpi: float):
    """Render the page to a BGR numpy array (OpenCV layout)."""
    import numpy as np

    zoom = dpi / 72
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)  # applies rotation
    rgb = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)
    return np.ascontiguousarray(rgb[..., ::-1])


def pixel_box_to_page(box: Sequence[float], page: pymupdf.Page, dpi: float) -> pymupdf.Rect:
    return pymupdf.Rect(box) * ~pixel_matrix(page, dpi)


def _item_points(item) -> list[pymupdf.Point]:
    kind = item[0]
    if kind == "l":
        return [item[1], item[2]]
    if kind == "c":  # control points bound the curve
        return list(item[1:5])
    if kind == "re":
        r = item[1]
        return [r.tl, r.br]
    if kind == "qu":
        q = item[1]
        return [q.ul, q.ur, q.ll, q.lr]
    return []


def _inside(points, rect: pymupdf.Rect, tol: float) -> bool:
    return bool(points) and all(
        rect.x0 - tol <= p.x <= rect.x1 + tol and rect.y0 - tol <= p.y <= rect.y1 + tol
        for p in points
    )


@dataclass
class PaintReport:
    paths: int = 0  # source paths touched
    items: int = 0  # line/curve/rect items repainted
    chars: int = 0  # text characters repainted
    seqnos: list[int] = field(default_factory=list)


def select_items(drawings: list[dict], rect: pymupdf.Rect, tol: float = 1.0):
    """Yield (path, [items]) with the items of each path that lie fully inside rect."""
    for path in drawings:
        width = path.get("width") or 0.0
        t = tol + width / 2
        r = path["rect"]  # zero width/height for axis-aligned lines, so grow before testing
        if not pymupdf.Rect(r.x0 - t, r.y0 - t, r.x1 + t, r.y1 + t).intersects(rect):
            continue
        items = [it for it in path["items"] if _inside(_item_points(it), rect, t)]
        if items:
            yield path, items


def _draw_items(shape: pymupdf.Shape, items) -> None:
    for it in items:
        kind = it[0]
        if kind == "l":
            shape.draw_line(it[1], it[2])
        elif kind == "c":
            shape.draw_bezier(it[1], it[2], it[3], it[4])
        elif kind == "re":
            shape.draw_rect(it[1])
        elif kind == "qu":
            shape.draw_quad(it[1])


def _paint_drawings(page, drawings, rect, color: Rgb, tol: float, report: PaintReport) -> None:
    for path, items in select_items(drawings, rect, tol):
        shape = page.new_shape()
        _draw_items(shape, items)
        stroke = path.get("color") is not None and path.get("type") in ("s", "fs")
        fill = path.get("fill") is not None and path.get("type") in ("f", "fs")
        whole = len(items) == len(path["items"])
        shape.finish(
            color=color if stroke else None,
            fill=color if fill and whole else None,  # partial fill would change the shape
            width=path.get("width") or 1.0,
            dashes=path.get("dashes") or None,
            lineCap=max(path.get("lineCap") or (0,)),
            lineJoin=path.get("lineJoin") or 0,
            closePath=bool(path.get("closePath")) and whole,
            even_odd=bool(path.get("even_odd")),
            stroke_opacity=path.get("stroke_opacity") or 1,
            fill_opacity=path.get("fill_opacity") or 1,
        )
        shape.commit()
        report.paths += 1
        report.items += len(items)
        report.seqnos.append(path.get("seqno", -1))


def _chars_in(page: pymupdf.Page, rect: pymupdf.Rect, tol: float) -> list[dict]:
    """Characters whose bbox lies inside rect: {c, size, origin, bbox}."""
    grown = rect + (-tol, -tol, tol, tol)
    out = []
    for block in page.get_text("rawdict")["blocks"]:
        for line in block.get("lines", []):
            if tuple(line["dir"]) != (1, 0):  # rotated text is not repainted
                continue
            for span in line["spans"]:
                for ch in span["chars"]:
                    bbox = pymupdf.Rect(ch["bbox"])
                    if ch["c"].strip() and bbox in grown:
                        out.append(
                            {
                                "c": ch["c"],
                                "size": span["size"],
                                "origin": pymupdf.Point(ch["origin"]),
                                "bbox": bbox,
                            }
                        )
    return out


def _shrink(r: pymupdf.Rect, k: float = 0.25) -> pymupdf.Rect:
    dx, dy = r.width * k, r.height * k
    return pymupdf.Rect(r.x0 + dx, r.y0 + dy, r.x1 - dx, r.y1 - dy)


def paint_page(
    page: pymupdf.Page,
    rects: Sequence[tuple[pymupdf.Rect, Rgb]],
    tol: float = 1.0,
    text: bool = True,
) -> list[PaintReport]:
    """Recolour primitives inside each (rect, colour); returns a report per rect.

    Text inside a rect is removed with a redaction (only text, line art and images are kept)
    and written again in the colour with Helvetica, so the glyph shape may differ slightly."""
    drawings = page.get_drawings()  # read once, before overlays are added
    reports = [PaintReport() for _ in rects]
    if text:
        found = [_chars_in(page, rect, tol) for rect, _ in rects]
        for chars in found:
            for ch in chars:
                page.add_redact_annot(_shrink(ch["bbox"]))
        if any(found):
            page.apply_redactions(
                images=pymupdf.PDF_REDACT_IMAGE_NONE,
                graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
                text=pymupdf.PDF_REDACT_TEXT_REMOVE,
            )
        for (_, color), chars, rep in zip(rects, found, reports, strict=True):
            for ch in chars:
                page.insert_text(
                    ch["origin"], ch["c"], fontsize=ch["size"], fontname="helv", color=color
                )
            rep.chars = len(chars)
    for (rect, color), rep in zip(rects, reports, strict=True):
        _paint_drawings(page, drawings, rect, color, tol, rep)
    return reports
