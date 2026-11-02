import pytest

pymupdf = pytest.importorskip("pymupdf")

from symbol_spotting.vector_paint import (  # noqa: E402
    paint_page,
    pixel_box_to_page,
    pixel_matrix,
    render,
)

RED = (1.0, 0.0, 0.0)


def _page(rotation: int = 0):
    doc = pymupdf.open()
    page = doc.new_page(width=300, height=200)
    page.draw_line((0, 60), (300, 60), color=(0, 0, 0), width=2)  # wall through the symbol
    page.draw_circle((60, 60), 10, color=(0, 0, 0), width=1)  # symbol
    page.draw_rect(pymupdf.Rect(200, 120, 220, 140), color=(0, 0, 0), fill=(0, 0, 0))  # other
    page.insert_text((56, 64), "F", fontsize=10)
    page.set_rotation(rotation)
    return doc, page


def _colored(page, color):
    return [d for d in page.get_drawings() if d.get("color") == color or d.get("fill") == color]


@pytest.mark.parametrize("rotation", [0, 90])
def test_pixel_box_round_trip(rotation):
    _, page = _page(rotation)
    rect = pymupdf.Rect(40, 30, 60, 50)
    box_px = rect * pixel_matrix(page, 144)
    back = pixel_box_to_page(tuple(box_px), page, 144)
    assert tuple(back) == pytest.approx(tuple(rect), abs=1e-6)


def test_render_shape_follows_rotation():
    _, page = _page(90)
    img = render(page, 72)
    assert img.shape[:2] == (300, 200)  # rotated page is portrait


def test_paints_symbol_not_wall():
    _, page = _page()
    (rep,) = paint_page(page, [(pymupdf.Rect(48, 48, 72, 72), RED)])
    assert rep.items == 4 and rep.paths == 1  # circle = 4 bezier curves; wall not selected
    assert rep.chars == 1
    red = _colored(page, RED)
    assert len(red) == 1
    assert tuple(red[0]["rect"]) == pytest.approx((50, 50, 70, 70), abs=0.5)
    words = page.get_text("words")
    assert [w[4] for w in words] == ["F"]  # text was replaced, not duplicated


def test_filled_shape_keeps_fill():
    _, page = _page()
    paint_page(page, [(pymupdf.Rect(195, 115, 225, 145), RED)], text=False)
    red = _colored(page, RED)
    assert len(red) == 1 and red[0]["fill"] == RED


def test_empty_box_paints_nothing():
    _, page = _page()
    (rep,) = paint_page(page, [(pymupdf.Rect(100, 150, 120, 170), RED)])
    assert (rep.paths, rep.items, rep.chars) == (0, 0, 0)
    assert not _colored(page, RED)


def test_rotated_page_overlay_lands_on_symbol():
    _, page = _page(90)
    rect_px = pymupdf.Rect(48, 48, 72, 72) * pixel_matrix(page, 72)
    rect = pixel_box_to_page(tuple(rect_px), page, 72)
    (rep,) = paint_page(page, [(rect, RED)], text=False)
    assert rep.items == 4
    red = _colored(page, RED)
    assert tuple(red[0]["rect"]) == pytest.approx((50, 50, 70, 70), abs=0.5)


@pytest.mark.parametrize("rotation", [0, 90, 270])
def test_render_pixels_match_pixel_matrix(rotation):
    import numpy as np

    doc = pymupdf.open()
    page = doc.new_page(width=300, height=200)
    page.draw_rect(pymupdf.Rect(200, 120, 220, 140), color=None, fill=(0, 0, 0))
    page.set_rotation(rotation)
    img = render(page, 144)
    ys, xs = np.where(img[..., 0] < 128)
    expected = pymupdf.Rect(200, 120, 220, 140) * pixel_matrix(page, 144)
    got = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
    assert got == pytest.approx(tuple(expected), abs=1.5)
