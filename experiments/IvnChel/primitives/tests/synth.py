"""Синтетические PDF и SVG для тестов: тест сам рисует знак и знает правильный ответ.

Все координаты здесь — в системе неповёрнутой страницы PDF (как их видит `get_drawings`).
"""

from __future__ import annotations

from pathlib import Path

import pymupdf

BLACK = (0, 0, 0)


def basic_page(path: Path, rotate: int = 0, layer: str | None = None) -> Path:
    """Лист 200×100: отрезок, окружность, текст «AB», прямоугольник и тонкий залитый полигон.

    Отрезок рисуется в слое `layer`, если он задан.
    """
    doc = pymupdf.open()
    page = doc.new_page(width=200, height=100)
    oc = doc.add_ocg(layer) if layer else 0
    page.draw_line((10, 20), (60, 20), color=BLACK, width=1.5, oc=oc)  # путь 0
    page.draw_circle((100, 50), 10, color=BLACK, width=1)  # путь 1: четыре кривые Безье
    page.draw_rect(pymupdf.Rect(140, 10, 170, 30), color=BLACK, width=1)  # путь 2: `re`
    # путь 3: «линия», нарисованная узким залитым четырёхугольником (как в 8_petrovich)
    page.draw_polyline([(10, 70), (80, 70), (80, 70.4), (10, 70.4)], color=None, fill=BLACK,
                       width=0, closePath=True)
    # путь 4: такая же узкая полоса, но белая — это маска («ластик»), а не линия
    page.draw_polyline([(10, 90), (80, 90), (80, 90.4), (10, 90.4)], color=None, fill=(1, 1, 1),
                       width=0, closePath=True)
    page.insert_text((120, 80), "AB", fontsize=10)
    # одна строка текста: знак «VP» и описание через пробелы (как в 02_renee)
    page.insert_text((120, 95), "VP     LAMP", fontsize=6)
    if rotate:
        page.set_rotation(rotate)
    doc.save(path)
    return path


def basic_svg(path: Path) -> Path:
    """SVG 200×100 с одним отрезком и текстом — как листы из svg.zip (Inkscape: path + text)."""
    path.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="200" height="100" viewBox="0 0 200 100">'
        '<path d="M 10 20 L 60 20" stroke="black" stroke-width="1" fill="none"/>'
        '<text x="120" y="80" font-size="10" font-family="Helvetica">AB</text>'
        "</svg>",
        encoding="utf-8",
    )
    return path


def cell_symbol(page: pymupdf.Page, x: float, y: float) -> None:
    """Знак в квадрате 20×20 с левым верхним углом (x, y): окружность с крестом и буква «S».

    Знак не касается краёв квадрата: отступ 3 pt.
    """
    cx, cy = x + 10, y + 10
    # почти белый фон ячейки из двух треугольников (как в 9_tdm): на бумаге не виден
    for tri in ([(x, y), (x + 20, y + 20), (x, y + 20)], [(x, y), (x + 20, y), (x + 20, y + 20)]):
        page.draw_polyline(tri, color=(0.988,) * 3, fill=(0.988,) * 3, width=0, closePath=True)
    page.draw_circle((cx, cy), 6, color=BLACK, width=0.8)
    page.draw_line((cx - 4, cy), (cx + 4, cy), color=BLACK, width=0.8)
    page.draw_line((cx, cy - 4), (cx, cy + 4), color=BLACK, width=0.8)
    page.insert_text((cx + 1.5, cy + 3), "S", fontsize=4)


def legend_table(path: Path, separate_cells: bool, rotate: int = 0) -> tuple[Path, list[tuple]]:
    """Таблица легенды: 3 строки, в каждой ячейка 20×20 со знаком и описание справа.

    `separate_cells=False` — сетка таблицы из длинных линий через всю таблицу.
    `separate_cells=True` — каждая ячейка обведена своими четырьмя короткими отрезками,
    ровно по рамке ячейки (худший случай: рамка эталона совпадает с ячейкой).
    Возвращает путь и рамки ячеек `(x, y, w, h)` в координатах неповёрнутой страницы.
    """
    doc = pymupdf.open()
    page = doc.new_page(width=300, height=150)
    x0, y0, n = 20.0, 20.0, 3
    cells = [(x0, y0 + 20 * k, 20.0, 20.0) for k in range(n)]
    if separate_cells:
        for x, y, w, h in cells:
            for a, b in [((x, y), (x + w, y)), ((x + w, y), (x + w, y + h)),
                         ((x + w, y + h), (x, y + h)), ((x, y + h), (x, y))]:
                page.draw_line(a, b, color=BLACK, width=0.5)
            # ячейка описания справа делит с ячейкой знака правый край
            page.draw_line((x + w, y), (x + w + 100, y), color=BLACK, width=0.5)
            page.draw_line((x + w, y + h), (x + w + 100, y + h), color=BLACK, width=0.5)
    else:
        for k in range(n + 1):  # горизонтали через всю таблицу
            page.draw_line((x0, y0 + 20 * k), (x0 + 120, y0 + 20 * k), color=BLACK, width=0.5)
        for xv in (x0, x0 + 20, x0 + 120):  # вертикали через всю таблицу
            page.draw_line((xv, y0), (xv, y0 + 20 * n), color=BLACK, width=0.5)
    for x, y, _, _ in cells:
        cell_symbol(page, x, y)
        page.insert_text((x + 25, y + 13), "Socket outlet", fontsize=6)
    if rotate:
        page.set_rotation(rotate)
    doc.save(path)
    return path, cells


def lone_rect_symbol(path: Path) -> tuple[Path, tuple]:
    """Знак-прямоугольник 30×15 без таблицы вокруг; рамка эталона плотно по нему."""
    doc = pymupdf.open()
    page = doc.new_page(width=200, height=100)
    page.draw_rect(pymupdf.Rect(50, 40, 80, 55), color=BLACK, width=1)
    page.draw_line((50, 40), (80, 55), color=BLACK, width=1)
    doc.save(path)
    return path, (50.0, 40.0, 30.0, 15.0)
